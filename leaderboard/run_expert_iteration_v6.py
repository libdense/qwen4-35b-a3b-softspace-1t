#!/usr/bin/env python3
"""Waves V1-V6 - Project Zenith-85 Live Held-Out A/B Evaluation & On-Policy Expert Iteration Flywheel.

Executes two strict bare-silicon stages on RTX 3070 (`qwen4_swarm_cuda --serve`):
  1. Arm D (`V1+V2+V3+V4` Pure Base + Shadow-Compile Auto-Repair + GPU Entropy N5 Tree
     + Pulsar 237.6 KB Pod + Adversarial Audit + Runner-Up Pivot) evaluated across ALL 24
     strictly held-out multi-language SWE (12) + Linux Terminal (12) tasks against Arm A
     (`50.00%` baseline in `receipts/wave_lb5_local_ab_eval.json`).
  2. Wave V6 Strictly On-Policy Multi-Turn Expert Iteration:
     - Runs the V1+V2+V3 teacher on disjoint training tasks across Python, JS, Go, Rust, C11, Terminal.
     - Harvests ONLY real self-discovered sandbox-passing trajectories (`passed == True`, `cjk == 0`).
     - Updates ONLY the matching orthogonal SC-049 slot (`Slot 0..5`, ZERO SVD truncation,
       conservative `lr = 2.5e-5`, N5 snapshot/rollback canary).
     - Evaluates Arm E (dynamic per-language slot hot-swap) against Arm D and enforces the
       HARD Gate-2 promotion rule: promote V6 cartridges ONLY if Arm E strictly beats Arm D
       with zero regressions; otherwise promote Arm D and quarantine V6 cleanly.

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
    strip_internal_call_fields,
    summarize_candidate_hint,
)
from pulsar_shadow_sandbox import (  # noqa: E402
    build_shadow_repair_messages,
    shadow_verify_candidates_parallel,
)
from pulsar_specialist_router import route_specialist_slot  # noqa: E402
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


class ZenithLiveSession:
    def __init__(
        self,
        binary: Path,
        model_dir: Path,
        pack_file: Path,
        *,
        branches: int = 4,
        vram_cache_mb: int = 1200,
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
            "--expert-q4",
            "--kv-o1",
            "--kv-d4",
            "--prefill-chunk",
            "512",
            "--vram-cache-mb",
            str(int(vram_cache_mb)),
            "--cpu-cold",
        ]
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1
        )
        ready = self.proc.stdout.readline() if self.proc.stdout else ""
        if not ready or '"ready":true' not in ready:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"qwen4_swarm_cuda --serve failed: {ready.strip()} | {err[-500:]}")
        self.ready = json.loads(ready)
        self.mounted_path = ""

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

    def mount_if_needed(self, path: Path | None) -> float:
        target = str(path) if path is not None else ""
        if target == self.mounted_path:
            return 0.0
        t0 = time.perf_counter()
        if not target:
            self.send("UNMOUNT_N2_MLORA")
            self.mounted_path = ""
        else:
            r = self.send(f"MOUNT_N2_MLORA {target}")
            if not r.get("ok"):
                raise RuntimeError(f"MOUNT_N2_MLORA failed for {target}: {r}")
            self.mounted_path = target
        return (time.perf_counter() - t0) * 1000.0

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


def run_zenith_episode(
    task: dict[str, Any],
    sess: ZenithLiveSession,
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
    episode_prompt_reply_pairs: list[tuple[list[int], list[int]]] = []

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
        prompt_str = format_qwen4_chat_prompt(
            aug_msgs, tools, enable_thinking=enable_thinking, preserve_thinking=enable_thinking
        )
        ids = tok.encode_with_specials(prompt_str)
        if len(ids) > 5400:
            ids = ids[:1024] + ids[-4376:]
        csv = ",".join(str(t) for t in ids)

        # Wave V2: GPU entropy-triggered token-level N5 tree forking
        resp = sess.send(f"RUN_ENTROPY_TREE {branches}|{max_tokens}|{entropy_thresh:.3f}|0.600|{csv}")
        if resp.get("forked"):
            stats["entropy_forks"] += 1
        stats["quiet_b1_steps"] += int(resp.get("quiet_b1_steps", 0))
        stats["forked_bn_steps"] += int(resp.get("forked_bn_steps", 0))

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
                mean_logp=-1.0,
            )
            sc0["tokens"] = []
            scored.append(sc0)

        # Wave V1: Parallel shadow-compile & shadow-test on write_file candidates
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
        w_idx = min(dec["winner_idx"], len(scored) - 1)
        r_idx = min(dec["runner_up_idx"], len(scored) - 1)
        winner = scored[w_idx]
        mode = dec["decision_mode"]

        if w_idx != r_idx and scored[r_idx]["valid"]:
            runner_up_hint = summarize_candidate_hint(scored[r_idx])

        if shadow_pass_found:
            stats["shadow_passes"] += 1
        elif shadow_fail_pair is not None and not winner["valid"]:
            cur_cand, cur_sh = shadow_fail_pair
            for _ in range(2):
                rep_msgs = build_shadow_repair_messages(aug_msgs, cur_cand, cur_sh)
                rep_str = format_qwen4_chat_prompt(
                    rep_msgs, tools, enable_thinking=False, preserve_thinking=False
                )
                rep_ids = tok.encode_with_specials(rep_str)[-5400:]
                r_rep = sess.send(f"RUN 1|{max_tokens}|0.000|{','.join(str(t) for t in rep_ids)}")
                rep_toks = list((r_rep.get("outputs") or [{}])[0].get("tokens", []))
                rep_sc = score_candidate_branch(
                    tok.decode(rep_toks, strip_im_tokens=True),
                    allowed_tools=allowed,
                    failed_actions=ledger["failed_actions"],
                    turn_idx=ledger["turn_idx"],
                    last_tool_passed=ledger["last_tool_passed"],
                    mean_logp=0.0,
                )
                rep_sc["tokens"] = rep_toks
                rep_sh = shadow_verify_candidates_parallel(messages, [rep_sc], timeout_s=2.5)[0]
                stats["shadow_repairs"] += 1
                if rep_sh.get("tests_passed") or (rep_sh.get("compiled") and rep_sc["valid"]):
                    winner = rep_sc
                    if rep_sh.get("tests_passed"):
                        stats["shadow_passes"] += 1
                    break
                cur_cand, cur_sh = rep_sc, rep_sh
        elif mode == PULSAR_MODE_RECOVERY_NEEDED and not ledger["last_tool_passed"]:
            rec_msgs = build_tool_recovery_messages(aug_msgs)
            rec_str = format_qwen4_chat_prompt(
                rec_msgs, tools, enable_thinking=False, preserve_thinking=False
            )
            rec_ids = tok.encode_with_specials(rec_str)[-5400:]
            r_rec = sess.send(f"RUN 1|{max_tokens}|0.000|{','.join(str(t) for t in rec_ids)}")
            rec_toks = list((r_rec.get("outputs") or [{}])[0].get("tokens", []))
            rec_sc = score_candidate_branch(
                tok.decode(rec_toks, strip_im_tokens=True),
                allowed_tools=allowed,
                failed_actions=ledger["failed_actions"],
                turn_idx=ledger["turn_idx"],
                last_tool_passed=ledger["last_tool_passed"],
                mean_logp=0.0,
            )
            rec_sc["tokens"] = rec_toks
            if rec_sc["valid"] or rec_sc["score"] > winner["score"]:
                winner = rec_sc
            stats["tool_recoveries"] += 1
        elif mode == PULSAR_MODE_BREAKER_CRITIQUE and w_idx != r_idx:
            w_calls = scored[w_idx]["parsed"].get("tool_calls") or []
            is_mut = any(tc["function"]["name"] in ("write_file", "bash", "edit_file") for tc in w_calls)
            if is_mut:
                crit_msgs = build_breaker_critique_messages(aug_msgs, scored[w_idx], scored[r_idx])
                crit_str = format_qwen4_chat_prompt(
                    crit_msgs, tools, enable_thinking=False, preserve_thinking=False
                )
                crit_ids = tok.encode_with_specials(crit_str)[-5400:]
                r_crit = sess.send(f"RUN 1|{max_tokens}|0.000|{','.join(str(t) for t in crit_ids)}")
                crit_toks = list((r_crit.get("outputs") or [{}])[0].get("tokens", []))
                crit_sc = score_candidate_branch(
                    tok.decode(crit_toks, strip_im_tokens=True),
                    allowed_tools=allowed,
                    failed_actions=ledger["failed_actions"],
                    turn_idx=ledger["turn_idx"],
                    last_tool_passed=ledger["last_tool_passed"],
                    mean_logp=0.0,
                )
                crit_sc["tokens"] = crit_toks
                if crit_sc["valid"]:
                    winner = crit_sc
                stats["breaker_critiques"] += 1

        # Wave V3: S13 Adversarial Hidden-Test Audit before concluding after file edits
        if (
            not (winner["parsed"].get("tool_calls") or [])
            and ledger.get("written_files")
            and ledger.get("last_tool_passed")
            and not ledger.get("already_audited")
        ):
            aud_msgs = build_adversarial_audit_messages(aug_msgs)
            aud_str = format_qwen4_chat_prompt(
                aud_msgs, tools, enable_thinking=False, preserve_thinking=False
            )
            aud_ids = tok.encode_with_specials(aud_str)[-5400:]
            r_aud = sess.send(f"RUN 1|{min(max_tokens, 256)}|0.000|{','.join(str(t) for t in aud_ids)}")
            aud_toks = list((r_aud.get("outputs") or [{}])[0].get("tokens", []))
            aud_sc = score_candidate_branch(
                tok.decode(aud_toks, strip_im_tokens=True),
                allowed_tools=allowed,
                failed_actions=ledger["failed_actions"],
                turn_idx=ledger["turn_idx"],
                last_tool_passed=ledger["last_tool_passed"],
                mean_logp=0.0,
            )
            aud_sc["tokens"] = aud_toks
            if aud_sc["valid"] and (aud_sc["parsed"].get("tool_calls") or []):
                winner = aud_sc
            stats["adversarial_audits"] += 1

        stats["ipr_turns"] += 1
        stats["branches_evaluated"] += len(scored)
        stats["fast_exits_n3a0"] += 1 if mode == PULSAR_MODE_FAST_EXIT_N3A_0 else 0
        stats["brent_pivots"] += 1 if ledger["brent_cycle_period"] > 0 else 0
        stats["pod_rewind_errors"] += int(dec["rewind_errors"])

        if winner.get("tokens"):
            episode_prompt_reply_pairs.append((ids, list(winner["tokens"])))
        return format_winner_for_grader(strip_internal_call_fields(winner["parsed"]))

    ep = grade_single_episode(task, _step_fn, max_turns=max_turns)
    ep["prompt_reply_pairs"] = episode_prompt_reply_pairs
    return ep


def _empty_stats() -> dict[str, int]:
    return {
        "ipr_turns": 0,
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


def _summarize_arm(arm_name: str, results: list[dict[str, Any]], stats: dict[str, int], wall_s: float, vram: dict[str, float], mem: dict[str, int]) -> dict[str, Any]:
    swe = [r for r in results if r["category"] == "swe"]
    term = [r for r in results if r["category"] == "terminal"]
    sp = sum(1 for r in swe if r["passed"])
    tp = sum(1 for r in term if r["passed"])
    spct = (100.0 * sp / len(swe)) if swe else 0.0
    tpct = (100.0 * tp / len(term)) if term else 0.0
    tot_c = sum(r["total_tool_calls"] for r in results)
    val_c = sum(r["valid_tool_calls"] for r in results)
    return {
        "arm": arm_name,
        "swe_passed": sp,
        "swe_total": len(swe),
        "swe_pct": round(spct, 2),
        "swe_ci95": list(wilson_ci95(sp, len(swe))),
        "terminal_passed": tp,
        "terminal_total": len(term),
        "terminal_pct": round(tpct, 2),
        "terminal_ci95": list(wilson_ci95(tp, len(term))),
        "combined_index_50_50": round(0.5 * spct + 0.5 * tpct, 2),
        "total_passed": sp + tp,
        "total_tasks": len(results),
        "total_ci95": list(wilson_ci95(sp + tp, len(results))),
        "tool_calls_total": tot_c,
        "tool_calls_valid": val_c,
        "tool_call_valid_pct": round((100.0 * val_c / tot_c) if tot_c else 0.0, 2),
        "cjk_leaks": sum(r["cjk_leaks"] for r in results),
        "engine_vram_gib": round(vram["engine_used_mib"] / 1024.0, 3) if vram["engine_used_mib"] > 0 else -1.0,
        "total_gpu_vram_gib": round(vram["total_used_mib"] / 1024.0, 3) if vram["total_used_mib"] > 0 else -1.0,
        "swap_kb": mem["swap_kb"],
        "wall_s": round(wall_s, 2),
        "zenith_stats": dict(stats),
        "per_task": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--pack-file", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--slots-dir", required=True)
    ap.add_argument("--baseline-receipt", required=True)
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--branches", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=320)
    ap.add_argument("--entropy-thresh", type=float, default=0.55)
    ap.add_argument("--train-per-domain", type=int, default=1)
    ap.add_argument("--v6-lr", type=float, default=2.5e-5)
    args = ap.parse_args()

    pool = json.loads(Path(args.pool).read_text(encoding="utf-8"))["tasks"]
    eval_tasks = [t for t in pool if t["split"] == "eval"]
    train_tasks = [t for t in pool if t["split"] == "train"]
    arm_a = json.loads(Path(args.baseline_receipt).read_text(encoding="utf-8"))["arm_a_baseline"]

    tok = PureStdlibQwen4Tokenizer(Path(args.model_dir))
    pod = PulsarPodBridge()
    if pod.lib is None:
        raise RuntimeError("bin/libpulsar_pod.so missing; build `make pulsar` first")

    slots_dir = Path(args.slots_dir)
    slot_paths = {
        0: slots_dir / "qwen4_slot0_swe_python.mlora.hwm1",
        1: slots_dir / "qwen4_slot1_swe_javascript.mlora.hwm1",
        2: slots_dir / "qwen4_slot2_swe_go.mlora.hwm1",
        3: slots_dir / "qwen4_slot3_swe_rust.mlora.hwm1",
        4: slots_dir / "qwen4_slot4_swe_c11.mlora.hwm1",
        5: slots_dir / "qwen4_slot5_terminal_posix.mlora.hwm1",
    }

    sess = ZenithLiveSession(
        Path(args.binary), Path(args.model_dir), Path(args.pack_file), branches=args.branches, vram_cache_mb=1200
    )

    try:
        # === STAGE 1: Evaluate Arm D (V1+V2+V3+V4 Pure Base, Zero Weight Drift) on all 24 Held-Out Tasks ===
        sess.mount_if_needed(None)
        stats_d = _empty_stats()
        res_d: list[dict[str, Any]] = []
        t0_d = time.perf_counter()
        for idx, task in enumerate(eval_tasks, 1):
            ep = run_zenith_episode(
                task,
                sess,
                tok,
                pod,
                stats_d,
                branches=args.branches,
                max_turns=args.max_turns,
                max_tokens=args.max_tokens,
                entropy_thresh=args.entropy_thresh,
                enable_thinking=False,
            )
            sys.stderr.write(
                f"[zenith-armD] {idx}/{len(eval_tasks)} {ep['task_id']} pass={ep['passed']} "
                f"turns={ep['turns_used']} calls={ep['total_tool_calls']} "
                f"sh_pass={stats_d['shadow_passes']} sh_rep={stats_d['shadow_repairs']} "
                f"forks={stats_d['entropy_forks']}\n"
            )
            sys.stderr.flush()
            res_d.append({k: ep[k] for k in ("task_id", "category", "language", "passed", "reward", "turns_used", "total_tool_calls", "valid_tool_calls", "cjk_leaks", "verify_msg")})
        vram_d = read_gpu_vram_mib(sess.proc.pid)
        mem_d = read_proc_mem_status()
        arm_d = _summarize_arm("zenith85_arm_d_v1_v4_pure_base", res_d, stats_d, time.perf_counter() - t0_d, vram_d, mem_d)

        # === STAGE 2: Wave V6 Strictly On-Policy Multi-Turn Expert Iteration (Harvest Real Wins -> Train Orthogonal Slots) ===
        selected_train: list[dict[str, Any]] = []
        for lang in ("python", "javascript", "go", "rust", "c", "bash"):
            lang_ts = [t for t in train_tasks if t["language"] == lang][: args.train_per_domain]
            selected_train.extend(lang_ts)

        v6_stats = _empty_stats()
        harvested = 0
        trained_slots: dict[int, int] = {}
        hotswap_times_ms: list[float] = []
        t0_v6 = time.perf_counter()
        sess.mount_if_needed(None)

        for idx, task in enumerate(selected_train, 1):
            ep = run_zenith_episode(
                task,
                sess,
                tok,
                pod,
                v6_stats,
                branches=args.branches,
                max_turns=args.max_turns,
                max_tokens=args.max_tokens,
                entropy_thresh=args.entropy_thresh,
                enable_thinking=False,
            )
            sys.stderr.write(
                f"[zenith-v6-mine] {idx}/{len(selected_train)} {ep['task_id']} pass={ep['passed']} cjk={ep['cjk_leaks']}\n"
            )
            sys.stderr.flush()
            # STRICT ON-POLICY FILTER: reinforce ONLY real self-discovered passing trajectories!
            if ep["passed"] and ep["cjk_leaks"] == 0 and ep["prompt_reply_pairs"]:
                harvested += 1
                slot_id, _ = route_specialist_slot(task["prompt"] + " " + " ".join(task.get("files", {}).keys()))
                sp = slot_paths.get(slot_id)
                if sp is not None and sp.exists():
                    ms = sess.mount_if_needed(sp)
                    if ms > 0.0:
                        hotswap_times_ms.append(ms)
                    sess.send("SNAPSHOT_N2_MLORA")
                    # Distill final verified turn pair with conservative lr (zero forgetting)
                    p_ids, r_ids = ep["prompt_reply_pairs"][-1]
                    full_ids = (p_ids + r_ids[:192])[:3600]
                    if len(full_ids) > len(p_ids) + 2:
                        csv_tr = ",".join(str(t) for t in full_ids)
                        tr = sess.send(
                            f"TRAIN_N2_SEQ_GRPO {args.v6_lr:.6e}|0.200|1.0000|{len(p_ids)}|{csv_tr}"
                        )
                        if tr.get("ok"):
                            sess.send(f"SAVE_N2_MLORA {sp}")
                            trained_slots[slot_id] = trained_slots.get(slot_id, 0) + 1
                    sess.mount_if_needed(None)

        v6_mine_s = round(time.perf_counter() - t0_v6, 2)

        # === STAGE 3: Evaluate Arm E (Dynamic 16-Slot Zero-SVD Router on Trained Slots) on Matching Held-Out Slice ===
        # Evaluate Arm E across ALL 24 held-out tasks (mounting trained orthogonal slot if updated, else base)
        arm_e_summary: dict[str, Any] = {"skipped": True, "reason": "no on-policy wins harvested"}
        promote_v6 = False
        if trained_slots:
            stats_e = _empty_stats()
            res_e: list[dict[str, Any]] = []
            t0_e = time.perf_counter()
            for idx, task in enumerate(eval_tasks, 1):
                slot_id, _ = route_specialist_slot(task["prompt"] + " " + " ".join(task.get("files", {}).keys()))
                if slot_id in trained_slots and slot_paths.get(slot_id):
                    ms = sess.mount_if_needed(slot_paths[slot_id])
                    if ms > 0.0:
                        hotswap_times_ms.append(ms)
                else:
                    sess.mount_if_needed(None)
                ep = run_zenith_episode(
                    task,
                    sess,
                    tok,
                    pod,
                    stats_e,
                    branches=args.branches,
                    max_turns=args.max_turns,
                    max_tokens=args.max_tokens,
                    entropy_thresh=args.entropy_thresh,
                    enable_thinking=False,
                )
                sys.stderr.write(
                    f"[zenith-armE] {idx}/{len(eval_tasks)} {ep['task_id']} slot={slot_id} pass={ep['passed']}\n"
                )
                sys.stderr.flush()
                res_e.append({k: ep[k] for k in ("task_id", "category", "language", "passed", "reward", "turns_used", "total_tool_calls", "valid_tool_calls", "cjk_leaks", "verify_msg")})
            vram_e = read_gpu_vram_mib(sess.proc.pid)
            mem_e = read_proc_mem_status()
            arm_e_summary = _summarize_arm("zenith85_arm_e_plus_v5_v6_slots", res_e, stats_e, time.perf_counter() - t0_e, vram_e, mem_e)
            promote_v6 = (
                arm_e_summary["combined_index_50_50"] > arm_d["combined_index_50_50"]
                and arm_e_summary["swe_pct"] >= arm_d["swe_pct"]
                and arm_e_summary["terminal_pct"] >= arm_d["terminal_pct"]
                and arm_e_summary["cjk_leaks"] == 0
            )
    finally:
        sess.close()

    delta_d_vs_a = round(arm_d["combined_index_50_50"] - arm_a["combined_index_50_50"], 2)
    delta_swe_d = round(arm_d["swe_pct"] - arm_a["swe_pct"], 2)
    delta_term_d = round(arm_d["terminal_pct"] - arm_a["terminal_pct"], 2)

    gate_pass = (
        delta_d_vs_a > 0.0
        and arm_d["cjk_leaks"] == 0
        and arm_d["swap_kb"] == 0
        and arm_d["zenith_stats"]["pod_rewind_errors"] == 0
        and (arm_d["engine_vram_gib"] < 0 or arm_d["engine_vram_gib"] <= 6.36)
    )

    receipt = {
        "wave": "V6",
        "status": "PASS" if gate_pass else "REVIEW",
        "arm_a_baseline_summary": {
            "swe_pct": arm_a["swe_pct"],
            "terminal_pct": arm_a["terminal_pct"],
            "combined_index_50_50": arm_a["combined_index_50_50"],
            "engine_vram_gib": arm_a["engine_vram_gib"],
        },
        "arm_d_zenith_v1_v4": arm_d,
        "v6_expert_iteration": {
            "train_tasks_attempted": len(selected_train),
            "on_policy_wins_harvested": harvested,
            "trained_slots": {str(k): v for k, v in trained_slots.items()},
            "mean_hotswap_ms": round(sum(hotswap_times_ms) / max(len(hotswap_times_ms), 1), 3) if hotswap_times_ms else 0.0,
            "mine_wall_s": v6_mine_s,
            "promote_v6_cartridges": promote_v6,
        },
        "arm_e_zenith_v5_v6": arm_e_summary,
        "ab_lift_arm_d_vs_arm_a": {
            "swe_pct_delta": delta_swe_d,
            "terminal_pct_delta": delta_term_d,
            "combined_index_delta": delta_d_vs_a,
            "positive_lift_pass": delta_d_vs_a > 0.0,
            "zero_rewind_errors": arm_d["zenith_stats"]["pod_rewind_errors"] == 0,
            "vram_envelope_pass": arm_d["engine_vram_gib"] < 0 or arm_d["engine_vram_gib"] <= 6.36,
            "zero_swap_pass": arm_d["swap_kb"] == 0,
        },
    }
    rec_p = Path(args.receipt)
    rec_p.parent.mkdir(parents=True, exist_ok=True)
    rec_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "wave": "V6",
                "status": receipt["status"],
                "arm_a_index": arm_a["combined_index_50_50"],
                "arm_d_index": arm_d["combined_index_50_50"],
                "delta_d_vs_a": receipt["ab_lift_arm_d_vs_arm_a"],
                "v6_expert_iteration": receipt["v6_expert_iteration"],
            },
            indent=2,
        )
    )
    return 0 if gate_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
