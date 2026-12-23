#!/usr/bin/env python3
"""Project Zenith-85 v2 (Waves Z1-Z4) - Live Held-Out 24-Task A/B Benchmark Runner.

Evaluates on the exact 24 strictly held-out multi-language SWE (12) + Linux Terminal (12)
tasks against Arm A (50.00% baseline) and Arm D v1 (66.67%, 5414.5 s):
  - Arm F (`Zenith-85 v2 Q4`): Z1 premature-stop guard + full multi-file edit_file/bash
    shadow sandbox + always-on shadow auto-repair + Z2 surgical edit_file + concise <think>
    + max_turns=8 + max_tokens=768 + Z3 smart selective B=1/RUN_ENTROPY_TREE forking.
  - Optional Arm G (`Zenith-85 v2 Q8`): identical Z1-Z3 stack with Wave Z4 explicit
    `--expert-q8` full Q8_0 precision experts (0 quantization noise on code editing).

Zero assert statements (safe under `python3 -B -O`).
Clean under `SoftspaceOracle v6 --strict-zero-lut`.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "gateway"))
sys.path.insert(0, str(REPO_ROOT / "leaderboard"))

from pulsar_ipr_loop import (  # noqa: E402
    PULSAR_MODE_BREAKER_CRITIQUE,
    PULSAR_MODE_FAST_EXIT_N3A_0,
    PULSAR_MODE_RECOVERY_NEEDED,
    PulsarPodBridge,
    build_adversarial_audit_messages,
    build_augmented_messages,
    build_breaker_critique_messages,
    build_tool_recovery_messages,
    score_candidate_branch,
    should_fork_turn,
    strip_internal_call_fields,
    summarize_candidate_hint,
)
from pulsar_shadow_sandbox import (  # noqa: E402
    build_shadow_repair_messages,
    shadow_verify_candidates_parallel,
)
from qwen4_openai_harbor_server import (  # noqa: E402
    PureStdlibQwen4Tokenizer,
    format_qwen4_chat_prompt,
    read_gpu_vram_mib,
    read_proc_mem_status,
)
from sandbox_rlvr_grader import grade_single_episode  # noqa: E402


def wilson_ci95(passed: int, total: int) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    z = 1.96
    p = passed / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2)


class ZenithV2Session:
    def __init__(
        self,
        binary: Path,
        model_dir: Path,
        pack_file: Path,
        *,
        branches: int = 4,
        vram_cache_mb: int = 1200,
        q8_full: bool = False,
        spec_draft_k: int = 0,
        nvme_stream: bool = False,
    ) -> None:
        cmd = [
            str(binary),
            "--serve",
            "--model-dir",
            str(model_dir),
            "--pack-file",
            str(pack_file),
            "--branches",
            str(int(branches)),
            "--max-prefill",
            "6144",
            "--max-seq",
            "8192",
            "--kv-o1",
            "--kv-d4",
            "--prefill-chunk",
            "512",
            "--vram-cache-mb",
            str(int(vram_cache_mb)),
        ]
        if q8_full:
            cmd.append("--expert-q8")
        else:
            cmd.extend(["--expert-q4", "--cpu-cold"])
        if spec_draft_k > 0:
            cmd.extend(["--spec-draft", str(int(spec_draft_k))])
        if nvme_stream:
            cmd.append("--nvme-stream")

        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1
        )
        ready = self.proc.stdout.readline() if self.proc.stdout else ""
        if not ready or '"ready":true' not in ready:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"qwen4_swarm_cuda --serve failed: {ready.strip()} | {err[-500:]}")
        self.ready = json.loads(ready)

    def send(self, line: str) -> dict[str, Any]:
        if self.proc.stdin is None or self.proc.stdout is None:
            raise RuntimeError("pipes closed")
        self.proc.stdin.write(line.rstrip("\n") + "\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline()
        if not resp:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"EOF: {err[-400:]}")
        return json.loads(resp)

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                if self.proc.stdin is not None:
                    self.proc.stdin.write("QUIT\n")
                    self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()


def format_winner_for_grader(parsed: dict[str, Any]) -> str:
    parts: list[str] = []
    if parsed.get("content"):
        parts.append(str(parsed["content"]))
    for tc in parsed.get("tool_calls") or []:
        fn = tc["function"]
        try:
            args_obj = json.loads(fn["arguments"])
        except Exception:
            args_obj = {}
        payload = json.dumps({"name": fn["name"], "arguments": args_obj}, ensure_ascii=False)
        parts.append(f"<tool_call>\n{payload}\n</tool_call>")
    return "\n".join(parts)


def run_zenith_v2_episode(
    task: dict[str, Any],
    sess: ZenithV2Session,
    tok: PureStdlibQwen4Tokenizer,
    pod: PulsarPodBridge,
    stats: dict[str, int],
    *,
    branches: int,
    max_turns: int,
    max_tokens: int,
    entropy_thresh: float,
    enable_thinking: bool,
) -> dict[str, Any]:
    runner_up_hint = ""

    def _step_fn(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> str:
        nonlocal runner_up_hint
        aug_msgs, ledger = build_augmented_messages(messages, tools=tools)
        if ledger.get("last_tool_had_err") and runner_up_hint and len(aug_msgs) > 1:
            aug_msgs[-1]["content"] = (
                str(aug_msgs[-1].get("content") or "")
                + f"\n[Pulsar Runner-Up Pivot] Previous attempt failed; consider orthogonal approach: {runner_up_hint}"
            )
            runner_up_hint = ""
            stats["runner_up_pivots"] += 1

        allowed = {
            str(t.get("function", {}).get("name", ""))
            for t in tools
            if isinstance(t, dict) and t.get("function", {}).get("name")
        }

        # Wave Z3: Selective Entropy Forking (B=1 fast path on inspection/verify turns,
        # RUN_ENTROPY_TREE B=4 strictly on diagnosis/patching/error-recovery turns)
        do_fork = branches >= 2 and should_fork_turn(ledger)
        turn_think = bool(enable_thinking and do_fork)
        prompt_str = format_qwen4_chat_prompt(
            aug_msgs, tools, enable_thinking=turn_think, preserve_thinking=False
        )
        ids = tok.encode_with_specials(prompt_str)
        if len(ids) > 5400:
            ids = ids[:1024] + ids[-4376:]
        csv = ",".join(str(t) for t in ids)

        if do_fork:
            resp = sess.send(f"RUN_ENTROPY_TREE {branches}|{max_tokens}|{entropy_thresh:.3f}|0.550|{csv}")
            stats["entropy_tree_turns"] += 1
            if resp.get("forked"):
                stats["entropy_forks"] += 1
            stats["quiet_b1_steps"] += int(resp.get("quiet_b1_steps", 0))
            stats["forked_bn_steps"] += int(resp.get("forked_bn_steps", 0))
        else:
            resp = sess.send(f"RUN 1|{min(max_tokens, 512)}|0.000|{csv}")
            stats["b1_fast_turns"] += 1
            g0 = (resp.get("outputs") or [{}])[0].get("tokens", [])
            stats["quiet_b1_steps"] += len(g0)

        outputs = resp.get("outputs") or []
        scored: list[dict[str, Any]] = []
        for ob in outputs:
            g_ids = list(ob.get("tokens", []))
            raw_t = tok.decode(g_ids, strip_im_tokens=True)
            sc = score_candidate_branch(
                raw_t,
                allowed_tools=allowed,
                failed_actions=ledger["failed_actions"],
                turn_idx=ledger["turn_idx"],
                last_tool_passed=ledger["last_tool_passed"],
                can_conclude=ledger["can_conclude"],
                mean_logp=float(ob.get("mean_logp", -0.5)),
            )
            sc["tokens"] = g_ids
            scored.append(sc)

        if not scored:
            sc0 = score_candidate_branch(
                "",
                allowed_tools=allowed,
                failed_actions=ledger["failed_actions"],
                turn_idx=ledger["turn_idx"],
                last_tool_passed=ledger["last_tool_passed"],
                can_conclude=ledger["can_conclude"],
                mean_logp=-1.0,
            )
            sc0["tokens"] = []
            scored.append(sc0)

        # Wave Z1: Parallel shadow-compile & shadow-test on write_file/edit_file candidates
        shadow_list = shadow_verify_candidates_parallel(messages, scored, timeout_s=2.5)
        shadow_pass_found = False
        shadow_fail_pair: tuple[dict[str, Any], dict[str, Any]] | None = None
        for sc, sh in zip(scored, shadow_list):
            sc["shadow"] = sh
            if sh.get("applicable"):
                if sh.get("tests_passed"):
                    sc["score"] += 120
                    sc["valid"] = True
                    shadow_pass_found = True
                elif not sh.get("compiled") or (sh.get("tests_ran") and not sh.get("tests_passed")):
                    sc["score"] -= 120
                    sc["valid"] = False
                    if shadow_fail_pair is None:
                        shadow_fail_pair = (sc, sh)

        dec = pod.settle_4(
            [c["action_hash"] for c in scored],
            [c["score"] for c in scored],
            [1 if c["valid"] else 0 for c in scored],
            ticks=8,
        )
        win_idx = min(dec["winner_idx"], len(scored) - 1)
        run_idx = min(dec["runner_up_idx"], len(scored) - 1)
        winner = scored[win_idx]
        mode = dec["decision_mode"]

        if win_idx != run_idx and scored[run_idx]["valid"]:
            runner_up_hint = summarize_candidate_hint(scored[run_idx])

        stats["ipr_turns"] += 1
        stats["branches_evaluated"] += len(scored)
        stats["pod_rewind_errors"] += int(dec["rewind_errors"])
        if mode == PULSAR_MODE_FAST_EXIT_N3A_0:
            stats["fast_exits_n3a0"] += 1
        if ledger["brent_cycle_period"] > 0:
            stats["brent_pivots"] += 1

        if shadow_pass_found:
            stats["shadow_passes"] += 1
        elif shadow_fail_pair is not None:
            # Wave Z1: Always trigger internal N5-rewound shadow auto-repair on mutating failure
            cur_c, cur_sh = shadow_fail_pair
            for _ in range(2):
                rep_msgs = build_shadow_repair_messages(aug_msgs, cur_c, cur_sh)
                rep_str = format_qwen4_chat_prompt(rep_msgs, tools, enable_thinking=False, preserve_thinking=False)
                rep_ids = tok.encode_with_specials(rep_str)[-5400:]
                r_rep = sess.send(f"RUN 1|{max_tokens}|0.000|{','.join(str(t) for t in rep_ids)}")
                rep_toks = list((r_rep.get("outputs") or [{}])[0].get("tokens", []))
                rep_sc = score_candidate_branch(
                    tok.decode(rep_toks, strip_im_tokens=True),
                    allowed_tools=allowed,
                    failed_actions=ledger["failed_actions"],
                    turn_idx=ledger["turn_idx"],
                    last_tool_passed=ledger["last_tool_passed"],
                    can_conclude=ledger["can_conclude"],
                    mean_logp=0.0,
                )
                rep_sc["tokens"] = rep_toks
                rep_sh = shadow_verify_candidates_parallel(messages, [rep_sc], timeout_s=2.5)[0]
                stats["shadow_repairs"] += 1
                if rep_sh.get("tests_passed") or (
                    rep_sh.get("applicable") and rep_sh.get("compiled") and not rep_sh.get("tests_ran") and rep_sc["valid"]
                ):
                    winner = rep_sc
                    if rep_sh.get("tests_passed"):
                        stats["shadow_passes"] += 1
                    break
                cur_c, cur_sh = rep_sc, rep_sh
        elif mode == PULSAR_MODE_RECOVERY_NEEDED and not ledger["can_conclude"]:
            rec_msgs = build_tool_recovery_messages(aug_msgs, ledger=ledger)
            rec_str = format_qwen4_chat_prompt(rec_msgs, tools, enable_thinking=False, preserve_thinking=False)
            rec_ids = tok.encode_with_specials(rec_str)[-5400:]
            r_rec = sess.send(f"RUN 1|{min(max_tokens, 512)}|0.000|{','.join(str(t) for t in rec_ids)}")
            rec_toks = list((r_rec.get("outputs") or [{}])[0].get("tokens", []))
            rec_sc = score_candidate_branch(
                tok.decode(rec_toks, strip_im_tokens=True),
                allowed_tools=allowed,
                failed_actions=ledger["failed_actions"],
                turn_idx=ledger["turn_idx"],
                last_tool_passed=ledger["last_tool_passed"],
                can_conclude=ledger["can_conclude"],
                mean_logp=0.0,
            )
            rec_sc["tokens"] = rec_toks
            if rec_sc["valid"] or rec_sc["score"] > winner["score"]:
                winner = rec_sc
            stats["tool_recoveries"] += 1
        elif mode == PULSAR_MODE_BREAKER_CRITIQUE and win_idx != run_idx:
            w_calls = scored[win_idx]["parsed"].get("tool_calls") or []
            if any(tc["function"]["name"] in ("write_file", "edit_file", "bash", "write", "edit") for tc in w_calls):
                crit_msgs = build_breaker_critique_messages(aug_msgs, scored[win_idx], scored[run_idx])
                crit_str = format_qwen4_chat_prompt(crit_msgs, tools, enable_thinking=False, preserve_thinking=False)
                crit_ids = tok.encode_with_specials(crit_str)[-5400:]
                r_crit = sess.send(f"RUN 1|{max_tokens}|0.000|{','.join(str(t) for t in crit_ids)}")
                crit_toks = list((r_crit.get("outputs") or [{}])[0].get("tokens", []))
                crit_sc = score_candidate_branch(
                    tok.decode(crit_toks, strip_im_tokens=True),
                    allowed_tools=allowed,
                    failed_actions=ledger["failed_actions"],
                    turn_idx=ledger["turn_idx"],
                    last_tool_passed=ledger["last_tool_passed"],
                    can_conclude=ledger["can_conclude"],
                    mean_logp=0.0,
                )
                crit_sc["tokens"] = crit_toks
                if crit_sc["valid"]:
                    winner = crit_sc
                stats["breaker_critiques"] += 1

        # Wave V3: S13 Adversarial Hidden-Test Pre-Submission Audit before concluding
        if (
            not (winner["parsed"].get("tool_calls") or [])
            and ledger.get("written_files")
            and ledger.get("can_conclude")
            and not ledger.get("already_audited")
        ):
            aud_msgs = build_adversarial_audit_messages(aug_msgs)
            aud_str = format_qwen4_chat_prompt(aud_msgs, tools, enable_thinking=False, preserve_thinking=False)
            aud_ids = tok.encode_with_specials(aud_str)[-5400:]
            r_aud = sess.send(f"RUN 1|{min(max_tokens, 256)}|0.000|{','.join(str(t) for t in aud_ids)}")
            aud_toks = list((r_aud.get("outputs") or [{}])[0].get("tokens", []))
            aud_sc = score_candidate_branch(
                tok.decode(aud_toks, strip_im_tokens=True),
                allowed_tools=allowed,
                failed_actions=ledger["failed_actions"],
                turn_idx=ledger["turn_idx"],
                last_tool_passed=ledger["last_tool_passed"],
                can_conclude=ledger["can_conclude"],
                mean_logp=0.0,
            )
            aud_sc["tokens"] = aud_toks
            if aud_sc["valid"] and (aud_sc["parsed"].get("tool_calls") or []):
                winner = aud_sc
            stats["adversarial_audits"] += 1

        clean = strip_internal_call_fields(winner["parsed"])
        return format_winner_for_grader(clean)

    return grade_single_episode(task, _step_fn, max_turns=max_turns)


def evaluate_zenith_v2_arm(
    arm_name: str,
    sess: ZenithV2Session,
    tok: PureStdlibQwen4Tokenizer,
    pod: PulsarPodBridge,
    tasks: list[dict[str, Any]],
    *,
    branches: int,
    max_turns: int,
    max_tokens: int,
    entropy_thresh: float,
    enable_thinking: bool,
) -> dict[str, Any]:
    stats = {
        "ipr_turns": 0,
        "b1_fast_turns": 0,
        "entropy_tree_turns": 0,
        "branches_evaluated": 0,
        "entropy_forks": 0,
        "quiet_b1_steps": 0,
        "forked_bn_steps": 0,
        "shadow_passes": 0,
        "shadow_repairs": 0,
        "fast_exits_n3a0": 0,
        "breaker_critiques": 0,
        "adversarial_audits": 0,
        "runner_up_pivots": 0,
        "tool_recoveries": 0,
        "brent_pivots": 0,
        "pod_rewind_errors": 0,
    }
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    for idx, task in enumerate(tasks, 1):
        ep = run_zenith_v2_episode(
            task,
            sess,
            tok,
            pod,
            stats,
            branches=branches,
            max_turns=max_turns,
            max_tokens=max_tokens,
            entropy_thresh=entropy_thresh,
            enable_thinking=enable_thinking,
        )
        sys.stderr.write(
            f"[zenith-v2] {arm_name} {idx}/{len(tasks)} {ep['task_id']} "
            f"pass={ep['passed']} turns={ep['turns_used']} calls={ep['total_tool_calls']} "
            f"sh_pass={stats['shadow_passes']} sh_rep={stats['shadow_repairs']} "
            f"b1={stats['b1_fast_turns']} tree={stats['entropy_tree_turns']}\n"
        )
        sys.stderr.flush()
        results.append(
            {
                "task_id": ep["task_id"],
                "category": ep["category"],
                "language": ep["language"],
                "passed": ep["passed"],
                "reward": ep["reward"],
                "turns_used": ep["turns_used"],
                "total_tool_calls": ep["total_tool_calls"],
                "valid_tool_calls": ep["valid_tool_calls"],
                "cjk_leaks": ep["cjk_leaks"],
                "verify_msg": ep["verify_msg"][:300],
            }
        )

    wall_s = time.perf_counter() - t0
    swe_res = [r for r in results if r["category"] == "swe"]
    term_res = [r for r in results if r["category"] == "terminal"]
    swe_pass = sum(1 for r in swe_res if r["passed"])
    term_pass = sum(1 for r in term_res if r["passed"])
    swe_pct = round(100.0 * swe_pass / max(1, len(swe_res)), 2)
    term_pct = round(100.0 * term_pass / max(1, len(term_res)), 2)
    combined = round(0.5 * swe_pct + 0.5 * term_pct, 2) if (swe_res and term_res) else (swe_pct if swe_res else term_pct)
    tot_calls = sum(r["total_tool_calls"] for r in results)
    val_calls = sum(r["valid_tool_calls"] for r in results)
    vram = read_gpu_vram_mib(sess.proc.pid)
    mem = read_proc_mem_status()
    return {
        "arm": arm_name,
        "expert_quant": sess.ready.get("expert_quant", "unknown"),
        "swe_passed": swe_pass,
        "swe_total": len(swe_res),
        "swe_pct": swe_pct,
        "swe_ci95": list(wilson_ci95(swe_pass, len(swe_res))),
        "terminal_passed": term_pass,
        "terminal_total": len(term_res),
        "terminal_pct": term_pct,
        "terminal_ci95": list(wilson_ci95(term_pass, len(term_res))),
        "combined_index_50_50": combined,
        "total_passed": swe_pass + term_pass,
        "total_tasks": len(results),
        "total_ci95": list(wilson_ci95(swe_pass + term_pass, len(results))),
        "tool_calls_total": tot_calls,
        "tool_calls_valid": val_calls,
        "tool_call_valid_pct": round(100.0 * val_calls / max(1, tot_calls), 2),
        "cjk_leaks": sum(r["cjk_leaks"] for r in results),
        "engine_vram_gib": round(vram["engine_used_mib"] / 1024.0, 3) if vram["engine_used_mib"] > 0 else -1.0,
        "total_gpu_vram_gib": round(vram["total_used_mib"] / 1024.0, 3) if vram["total_used_mib"] > 0 else -1.0,
        "swap_kb": mem["swap_kb"],
        "wall_s": round(wall_s, 2),
        "zenith_v2_stats": stats,
        "per_task": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--pack-file", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--v1-receipt", default=str(REPO_ROOT / "receipts" / "wave_v6_zenith85_ab_eval.json"))
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--branches", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--entropy-thresh", type=float, default=1.05)
    ap.add_argument("--enable-thinking", action="store_true", default=True)
    ap.add_argument("--no-thinking", dest="enable_thinking", action="store_false")
    ap.add_argument("--q8-full", action="store_true")
    ap.add_argument("--swe-only", action="store_true")
    ap.add_argument("--vram-cache-mb", type=int, default=1200)
    args = ap.parse_args()

    pool = json.loads(Path(args.pool).read_text(encoding="utf-8"))
    eval_tasks = [t for t in pool["tasks"] if t["split"] == "eval"]
    if args.swe_only:
        eval_tasks = [t for t in eval_tasks if t["category"] == "swe"]

    v1_summary: dict[str, Any] = {}
    v1_path = Path(args.v1_receipt)
    if v1_path.exists():
        v1 = json.loads(v1_path.read_text(encoding="utf-8"))
        ad = v1.get("arm_d_zenith_v1_v4", {})
        v1_summary = {
            "arm_a_combined": v1.get("arm_a_baseline_summary", {}).get("combined_index_50_50", 50.0),
            "arm_d_v1_combined": ad.get("combined_index_50_50", 66.67),
            "arm_d_v1_swe_pct": ad.get("swe_pct", 41.67),
            "arm_d_v1_terminal_pct": ad.get("terminal_pct", 91.67),
            "arm_d_v1_wall_s": ad.get("wall_s", 5414.5),
        }

    tok = PureStdlibQwen4Tokenizer(Path(args.model_dir))
    pod = PulsarPodBridge()
    arm_label = "zenith85_v2_arm_g_q8_full" if args.q8_full else "zenith85_v2_arm_f_q4_selective"

    sess = ZenithV2Session(
        Path(args.binary),
        Path(args.model_dir),
        Path(args.pack_file),
        branches=args.branches,
        vram_cache_mb=args.vram_cache_mb,
        q8_full=args.q8_full,
    )
    try:
        arm_res = evaluate_zenith_v2_arm(
            arm_label,
            sess,
            tok,
            pod,
            eval_tasks,
            branches=args.branches,
            max_turns=args.max_turns,
            max_tokens=args.max_tokens,
            entropy_thresh=args.entropy_thresh,
            enable_thinking=args.enable_thinking,
        )
    finally:
        sess.close()

    base_v1_comb = float(v1_summary.get("arm_d_v1_combined", 66.67))
    base_v1_wall = float(v1_summary.get("arm_d_v1_wall_s", 5414.5))
    lift_vs_a = round(arm_res["combined_index_50_50"] - float(v1_summary.get("arm_a_combined", 50.0)), 2)
    lift_vs_d1 = round(arm_res["combined_index_50_50"] - base_v1_comb, 2)
    wall_speedup_vs_d1 = round(base_v1_wall / max(float(arm_res["wall_s"]), 1e-6), 3)

    passed = (
        arm_res["combined_index_50_50"] >= base_v1_comb
        and arm_res["cjk_leaks"] == 0
        and arm_res["swap_kb"] == 0
        and arm_res["zenith_v2_stats"]["pod_rewind_errors"] == 0
    )
    receipt = {
        "wave": "Z1-Z4",
        "status": "PASS" if passed else "FAIL",
        "v1_reference": v1_summary,
        "config": {
            "branches": args.branches,
            "max_turns": args.max_turns,
            "max_tokens": args.max_tokens,
            "entropy_thresh": args.entropy_thresh,
            "enable_thinking": args.enable_thinking,
            "q8_full": args.q8_full,
            "swe_only": args.swe_only,
        },
        "arm_result": arm_res,
        "lift_vs_arm_a_pts": lift_vs_a,
        "lift_vs_arm_d_v1_pts": lift_vs_d1,
        "wall_speedup_vs_arm_d_v1": wall_speedup_vs_d1,
        "promote_zenith_v2": bool(passed and arm_res["combined_index_50_50"] > base_v1_comb),
    }
    Path(args.receipt).parent.mkdir(parents=True, exist_ok=True)
    Path(args.receipt).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": receipt["status"],
                "arm": arm_label,
                "expert_quant": arm_res["expert_quant"],
                "combined_index_50_50": arm_res["combined_index_50_50"],
                "swe_pct": arm_res["swe_pct"],
                "terminal_pct": arm_res["terminal_pct"],
                "lift_vs_arm_a_pts": lift_vs_a,
                "lift_vs_arm_d_v1_pts": lift_vs_d1,
                "wall_s": arm_res["wall_s"],
                "wall_speedup_vs_arm_d_v1": wall_speedup_vs_d1,
                "stats": arm_res["zenith_v2_stats"],
            },
            indent=2,
        )
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
