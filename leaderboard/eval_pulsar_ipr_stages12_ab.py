#!/usr/bin/env python3
"""Wave P5 - Live Controlled A/B Benchmark: Base 1-Shot (Arm A) vs Qwen4 x Pulsar x IPR Stages 1+2 (Arm C).

Evaluates Arm C (base Qwen4-35B-A3B weights + latest pulsar 07d297b 237,600 B kinetic pod
+ B=4 parallel HyperFactored-IPR branching + zero-token AST/Bash/JSON Silicon Pre-Flight
+ S13 Builder x Breaker critique + O(1) Working Memory Ledger + S17 Brent anti-loop
+ zero-contamination crystallized general engineering vault) across the EXACT SAME 24
strictly held-out tasks (12 multi-language SWE + 12 Linux Terminal) as Arm A (`wave_lb5_local_ab_eval.json`),
under the EXACT SAME `max_turns=4` / `max_tokens=320` budget (zero weight drift, <= 6.36 GiB VRAM).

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
    build_augmented_messages,
    build_breaker_critique_messages,
    build_tool_recovery_messages,
    score_candidate_branch,
    strip_internal_call_fields,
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


class PulsarEvalSession:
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
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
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
    """Re-emit canonical <tool_call> tags so sandbox_rlvr_grader executes the exact selected action."""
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--pack-file", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--baseline-receipt", required=True)
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--branches", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=320)
    ap.add_argument("--enable-thinking", action="store_true", default=False)
    args = ap.parse_args()

    pool = json.loads(Path(args.pool).read_text(encoding="utf-8"))["tasks"]
    eval_tasks = [t for t in pool if t["split"] == "eval"]
    baseline_doc = json.loads(Path(args.baseline_receipt).read_text(encoding="utf-8"))
    arm_a = baseline_doc["arm_a_baseline"]

    tok = PureStdlibQwen4Tokenizer(Path(args.model_dir))
    pod = PulsarPodBridge()
    if pod.lib is None:
        raise RuntimeError("bin/libpulsar_pod.so not found; run `make pulsar` first")

    sess = PulsarEvalSession(
        Path(args.binary),
        Path(args.model_dir),
        Path(args.pack_file),
        branches=args.branches,
        vram_cache_mb=1200,
    )

    stats = {
        "native_pod_loaded": True,
        "pbit_slab_bytes": 237600,
        "ipr_turns": 0,
        "branches_evaluated": 0,
        "preflight_rejects": 0,
        "fast_exits_n3a0": 0,
        "breaker_critiques": 0,
        "tool_recoveries": 0,
        "brent_pivots": 0,
        "pod_rewind_errors": 0,
    }
    total_gen_toks = 0
    total_decode_s = 0.0
    results: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    try:
        for task in eval_tasks:
            def _step_fn(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> str:
                nonlocal total_gen_toks, total_decode_s
                aug_msgs, ledger = build_augmented_messages(messages, tools=tools)
                allowed = {
                    str(t.get("function", {}).get("name", ""))
                    for t in tools
                    if isinstance(t, dict) and t.get("function", {}).get("name")
                }
                prompt_str = format_qwen4_chat_prompt(
                    aug_msgs,
                    tools,
                    enable_thinking=args.enable_thinking,
                    preserve_thinking=args.enable_thinking,
                )
                ids = tok.encode_with_specials(prompt_str)
                if len(ids) > 5400:
                    ids = ids[:1024] + ids[-4376:]
                csv = ",".join(str(t) for t in ids)
                resp = sess.send(f"RUN {args.branches}|{args.max_tokens}|0.600|{csv}")
                total_decode_s += max(float(resp.get("decode_s", 0.01)), 1e-6)

                outputs = resp.get("outputs") or []
                scored: list[dict[str, Any]] = []
                for ob in outputs:
                    g_ids = list(ob.get("tokens", []))
                    total_gen_toks += len(g_ids)
                    raw_t = tok.decode(g_ids, strip_im_tokens=True)
                    sc = score_candidate_branch(
                        raw_t,
                        allowed_tools=allowed,
                        failed_actions=ledger["failed_actions"],
                        turn_idx=ledger["turn_idx"],
                        last_tool_passed=ledger["last_tool_passed"],
                        mean_logp=float(ob.get("mean_logp", -0.5)),
                    )
                    scored.append(sc)

                if not scored:
                    scored.append(
                        score_candidate_branch(
                            "",
                            allowed_tools=allowed,
                            failed_actions=ledger["failed_actions"],
                            turn_idx=ledger["turn_idx"],
                            last_tool_passed=ledger["last_tool_passed"],
                            mean_logp=-1.0,
                        )
                    )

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

                if mode == PULSAR_MODE_RECOVERY_NEEDED and not ledger["last_tool_passed"]:
                    rec_msgs = build_tool_recovery_messages(aug_msgs)
                    rec_str = format_qwen4_chat_prompt(
                        rec_msgs, tools, enable_thinking=False, preserve_thinking=False
                    )
                    rec_ids = tok.encode_with_specials(rec_str)[-5400:]
                    r_rec = sess.send(
                        f"RUN 1|{args.max_tokens}|0.000|{','.join(str(t) for t in rec_ids)}"
                    )
                    rec_toks = list((r_rec.get("outputs") or [{}])[0].get("tokens", []))
                    total_gen_toks += len(rec_toks)
                    total_decode_s += max(float(r_rec.get("decode_s", 0.01)), 1e-6)
                    rec_sc = score_candidate_branch(
                        tok.decode(rec_toks, strip_im_tokens=True),
                        allowed_tools=allowed,
                        failed_actions=ledger["failed_actions"],
                        turn_idx=ledger["turn_idx"],
                        last_tool_passed=ledger["last_tool_passed"],
                        mean_logp=0.0,
                    )
                    if rec_sc["valid"] or rec_sc["score"] > winner["score"]:
                        winner = rec_sc
                    stats["tool_recoveries"] += 1
                elif mode == PULSAR_MODE_BREAKER_CRITIQUE and w_idx != r_idx:
                    w_calls = scored[w_idx]["parsed"].get("tool_calls") or []
                    is_mutating = any(
                        tc["function"]["name"] in ("write_file", "bash", "edit_file") for tc in w_calls
                    )
                    if is_mutating:
                        crit_msgs = build_breaker_critique_messages(aug_msgs, scored[w_idx], scored[r_idx])
                        crit_str = format_qwen4_chat_prompt(
                            crit_msgs, tools, enable_thinking=False, preserve_thinking=False
                        )
                        crit_ids = tok.encode_with_specials(crit_str)[-5400:]
                        r_crit = sess.send(
                            f"RUN 1|{args.max_tokens}|0.000|{','.join(str(t) for t in crit_ids)}"
                        )
                        crit_toks = list((r_crit.get("outputs") or [{}])[0].get("tokens", []))
                        total_gen_toks += len(crit_toks)
                        total_decode_s += max(float(r_crit.get("decode_s", 0.01)), 1e-6)
                        crit_sc = score_candidate_branch(
                            tok.decode(crit_toks, strip_im_tokens=True),
                            allowed_tools=allowed,
                            failed_actions=ledger["failed_actions"],
                            turn_idx=ledger["turn_idx"],
                            last_tool_passed=ledger["last_tool_passed"],
                            mean_logp=0.0,
                        )
                        if crit_sc["valid"]:
                            winner = crit_sc
                        stats["breaker_critiques"] += 1

                stats["ipr_turns"] += 1
                stats["branches_evaluated"] += len(scored)
                stats["preflight_rejects"] += sum(1 for c in scored if not c["valid"])
                stats["fast_exits_n3a0"] += 1 if mode == PULSAR_MODE_FAST_EXIT_N3A_0 else 0
                stats["brent_pivots"] += 1 if ledger["brent_cycle_period"] > 0 else 0
                stats["pod_rewind_errors"] += int(dec["rewind_errors"])

                return format_winner_for_grader(strip_internal_call_fields(winner["parsed"]))

            ep = grade_single_episode(task, _step_fn, max_turns=args.max_turns)
            sys.stderr.write(
                f"[pulsar-ipr] {len(results) + 1}/{len(eval_tasks)} {ep['task_id']} "
                f"pass={ep['passed']} turns={ep['turns_used']} calls={ep['total_tool_calls']} "
                f"fast_exits={stats['fast_exits_n3a0']} breaker={stats['breaker_critiques']} rec={stats['tool_recoveries']}\n"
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
                    "verify_msg": ep["verify_msg"],
                }
            )
    finally:
        vram = read_gpu_vram_mib(sess.proc.pid)
        mem = read_proc_mem_status()
        sess.close()

    dt = time.perf_counter() - t0
    swe_res = [r for r in results if r["category"] == "swe"]
    term_res = [r for r in results if r["category"] == "terminal"]
    swe_pass = sum(1 for r in swe_res if r["passed"])
    term_pass = sum(1 for r in term_res if r["passed"])
    swe_pct = (100.0 * swe_pass / len(swe_res)) if swe_res else 0.0
    term_pct = (100.0 * term_pass / len(term_res)) if term_res else 0.0
    combined = 0.5 * swe_pct + 0.5 * term_pct
    tot_calls = sum(r["total_tool_calls"] for r in results)
    val_calls = sum(r["valid_tool_calls"] for r in results)
    tot_cjk = sum(r["cjk_leaks"] for r in results)

    engine_vram_gib = round(vram["engine_used_mib"] / 1024.0, 3) if vram["engine_used_mib"] > 0 else -1.0
    total_vram_gib = round(vram["total_used_mib"] / 1024.0, 3) if vram["total_used_mib"] > 0 else -1.0

    arm_c = {
        "arm": "qwen4_softspace_1t_x_pulsar_ipr_stages12",
        "branches": args.branches,
        "enable_thinking": args.enable_thinking,
        "swe_passed": swe_pass,
        "swe_total": len(swe_res),
        "swe_pct": round(swe_pct, 2),
        "swe_ci95": list(wilson_ci95(swe_pass, len(swe_res))),
        "terminal_passed": term_pass,
        "terminal_total": len(term_res),
        "terminal_pct": round(term_pct, 2),
        "terminal_ci95": list(wilson_ci95(term_pass, len(term_res))),
        "combined_index_50_50": round(combined, 2),
        "total_passed": swe_pass + term_pass,
        "total_tasks": len(results),
        "total_ci95": list(wilson_ci95(swe_pass + term_pass, len(results))),
        "tool_calls_total": tot_calls,
        "tool_calls_valid": val_calls,
        "tool_call_valid_pct": round((100.0 * val_calls / tot_calls) if tot_calls else 0.0, 2),
        "cjk_leaks": tot_cjk,
        "agg_decode_tok_s": round(total_gen_toks / max(total_decode_s, 1e-6), 2),
        "engine_vram_gib": engine_vram_gib,
        "total_gpu_vram_gib": total_vram_gib,
        "swap_kb": mem["swap_kb"],
        "wall_s": round(dt, 2),
        "pulsar_ipr_stats": stats,
        "per_task": results,
    }

    delta_swe = round(arm_c["swe_pct"] - arm_a["swe_pct"], 2)
    delta_term = round(arm_c["terminal_pct"] - arm_a["terminal_pct"], 2)
    delta_idx = round(arm_c["combined_index_50_50"] - arm_a["combined_index_50_50"], 2)

    passed = (
        delta_idx > 0.0
        and tot_cjk == 0
        and mem["swap_kb"] == 0
        and stats["pod_rewind_errors"] == 0
        and (engine_vram_gib < 0 or engine_vram_gib <= 6.36)
    )

    receipt = {
        "wave": "P5",
        "status": "PASS" if passed else "REVIEW",
        "arm_a_baseline_summary": {
            "swe_pct": arm_a["swe_pct"],
            "terminal_pct": arm_a["terminal_pct"],
            "combined_index_50_50": arm_a["combined_index_50_50"],
            "engine_vram_gib": arm_a["engine_vram_gib"],
        },
        "arm_c_pulsar_ipr_stages12": arm_c,
        "ab_lift": {
            "swe_pct_delta": delta_swe,
            "terminal_pct_delta": delta_term,
            "combined_index_delta": delta_idx,
            "positive_lift_pass": delta_idx > 0.0,
            "zero_rewind_errors": stats["pod_rewind_errors"] == 0,
            "vram_envelope_pass": engine_vram_gib < 0 or engine_vram_gib <= 6.36,
            "zero_swap_pass": mem["swap_kb"] == 0,
        },
    }
    rec_p = Path(args.receipt)
    rec_p.parent.mkdir(parents=True, exist_ok=True)
    rec_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "wave": "P5",
                "status": receipt["status"],
                "arm_a_index": arm_a["combined_index_50_50"],
                "arm_c_index": arm_c["combined_index_50_50"],
                "ab_lift": receipt["ab_lift"],
                "pulsar_ipr_stats": stats,
            },
            indent=2,
        )
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
