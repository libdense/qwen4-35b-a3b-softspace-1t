#!/usr/bin/env python3
"""Project Zenith-85 v3 (Waves S1-S5) - Cross-Task MoE Batched + Two-Speed Merlin Funnel Benchmark.

Unifies all 5 Pure-Softspace speed levers over the exact 24 strictly held-out multi-language
SWE (12) + Linux Terminal (12) tasks:
  - Wave S1: Zero-token SwarmChamber silicon patch mutator (`ScMutArena8K` + `silicon_mutate_and_repair`)
  - Wave S2: Cross-task MoE expert batching (`RUN_MULTI_TASK` `B_tasks = 4` sharing ONE weight load!)
  - Wave S3: Two-Speed Merlin Funnel (`Tier-3` batched `Q4` -> `N3a = 0` vacuum exit for passing tasks ->
             `Tier-1` full `--expert-q8 --spec-draft 4` escalation ONLY on `N3a = 1` failing tail!)
  - Wave S4: Turn-0 coalesced workspace context + strided zero-sync GPU entropy probe
  - Wave S5: `ContextVaultO1` (`< 0.05 ms` `U58`-indexed zero-contamination invariant cards)

Zero assert statements (safe under `python3 -B -O`).
Clean under `SoftspaceOracle v6 --strict-zero-lut`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "gateway"))
sys.path.insert(0, str(REPO_ROOT / "leaderboard"))

from build_disjoint_agent_pool import materialize_task, run_verify  # noqa: E402
from pulsar_ipr_loop import (  # noqa: E402
    PULSAR_MODE_BREAKER_CRITIQUE,
    PULSAR_MODE_FAST_EXIT_N3A_0,
    PULSAR_MODE_RECOVERY_NEEDED,
    PulsarPodBridge,
    build_augmented_messages,
    build_tool_recovery_messages,
    score_candidate_branch,
    strip_internal_call_fields,
)
from pulsar_shadow_sandbox import (  # noqa: E402
    build_shadow_repair_messages,
    shadow_verify_candidates_parallel,
    silicon_mutate_and_repair,
)
from qwen4_openai_harbor_server import (  # noqa: E402
    PureStdlibQwen4Tokenizer,
    format_qwen4_chat_prompt,
    read_gpu_vram_mib,
    read_proc_mem_status,
)
from run_zenith_v2_ab import (  # noqa: E402
    ZenithV2Session,
    format_winner_for_grader,
    run_zenith_v2_episode,
)
from sandbox_rlvr_grader import (  # noqa: E402
    AGENT_SYSTEM_PROMPT,
    PI_AGENT_TOOLS,
    build_task_initial_context,
    count_cjk,
    execute_sandbox_tool,
    parse_tool_calls,
)


def wilson_ci95(passed: int, total: int) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    z = 1.96
    p = passed / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return round(max(0.0, center - half) * 100.0, 2), round(min(1.0, center + half) * 100.0, 2)


class MultiTaskQ4Session:
    def __init__(
        self,
        binary: Path,
        model_dir: Path,
        pack_file: Path,
        *,
        batch_tasks: int = 4,
        vram_cache_mb: int = 1100,
    ) -> None:
        cmd = [
            str(binary),
            "--serve",
            "--model-dir",
            str(model_dir),
            "--pack-file",
            str(pack_file),
            "--branches",
            str(int(batch_tasks)),
            "--max-prefill",
            "3072",
            "--max-seq",
            "4096",
            "--kv-q8",
            "--expert-q4",
            "--prefill-chunk",
            "512",
            "--vram-cache-mb",
            str(int(vram_cache_mb)),
        ]
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1
        )
        ready = self.proc.stdout.readline() if self.proc.stdout else ""
        if not ready or '"ready":true' not in ready:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"qwen4_swarm_cuda --kv-q8 failed: {ready.strip()} | {err[-500:]}")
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


def _init_episode_slot(task: dict[str, Any]) -> dict[str, Any]:
    td = tempfile.mkdtemp(prefix=f"z3_{task['id']}_")
    wd = Path(td)
    materialize_task(task, wd)
    return {
        "task": task,
        "td": td,
        "wd": wd,
        "messages": [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": build_task_initial_context(task)},
        ],
        "turns_used": 0,
        "total_tool_calls": 0,
        "valid_tool_calls": 0,
        "cjk_leaks": 0,
        "pending_override_msgs": None,
        "done": False,
    }


def run_tier3_batched_q4(
    tasks: list[dict[str, Any]],
    sess: MultiTaskQ4Session,
    tok: PureStdlibQwen4Tokenizer,
    pod: PulsarPodBridge,
    *,
    batch_tasks: int,
    max_turns: int,
    max_tokens: int,
    enable_thinking: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Wave S2 + S1 + S4 + S5: Work-stealing cross-task MoE batched execution (`B_tasks = 4`)."""
    allowed = {str(t["function"]["name"]) for t in PI_AGENT_TOOLS}
    queue = list(tasks)
    active: list[dict[str, Any]] = []
    finished: dict[str, dict[str, Any]] = {}
    stats: dict[str, Any] = {
        "s2_batched_waves": 0,
        "s2_total_gen_tokens": 0,
        "s2_total_decode_s": 0.0,
        "s1_silicon_repairs": 0,
        "s1_silicon_ms": 0.0,
        "shadow_passes": 0,
        "shadow_repair_queued": 0,
        "tool_recoveries_queued": 0,
        "pod_rewind_errors": 0,
    }

    t0 = time.perf_counter()
    try:
        while queue or active:
            while len(active) < batch_tasks and queue:
                active.append(_init_episode_slot(queue.pop(0)))
            if not active:
                break

            # Build prompts for all K active episodes in parallel
            csvs: list[str] = []
            ledgers: list[dict[str, Any]] = []
            aug_list: list[list[dict[str, Any]]] = []
            for slot in active:
                src_msgs = slot["pending_override_msgs"] or slot["messages"]
                aug_msgs, ledger = build_augmented_messages(src_msgs, tools=PI_AGENT_TOOLS)
                slot["pending_override_msgs"] = None
                ledgers.append(ledger)
                aug_list.append(aug_msgs)
                # Enable concise <think> only on patch-synthesis turns (not on final summary/test turns)
                turn_think = bool(enable_thinking and (not ledger.get("edited_since_test")) and (not ledger.get("can_conclude")))
                p_str = format_qwen4_chat_prompt(
                    aug_msgs, PI_AGENT_TOOLS, enable_thinking=turn_think, preserve_thinking=False
                )
                ids = tok.encode_with_specials(p_str)
                if len(ids) > 2900:
                    ids = ids[:768] + ids[-2132:]
                csvs.append(",".join(str(x) for x in ids))

            k_now = len(active)
            if k_now >= 2:
                resp = sess.send(f"RUN_MULTI_TASK {k_now}|{max_tokens}|0.000|{';'.join(csvs)}")
            else:
                resp = sess.send(f"RUN 1|{max_tokens}|0.000|{csvs[0]}")
            stats["s2_batched_waves"] += 1
            stats["s2_total_decode_s"] += float(resp.get("decode_s", 0.0))
            outputs = resp.get("outputs") or []

            # Score, shadow-verify, S1 zero-token mutate, and execute tools across active slots in parallel
            def _process_slot(idx: int) -> dict[str, Any]:
                slot = active[idx]
                ledger = ledgers[idx]
                aug_msgs = aug_list[idx]
                ob = outputs[idx] if idx < len(outputs) else {}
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
                local_ev = {
                    "gen_len": len(g_ids),
                    "s1_repaired": 0,
                    "s1_ms": 0.0,
                    "shadow_pass": 0,
                    "shadow_rep_q": 0,
                    "rec_q": 0,
                    "rewind_err": 0,
                }
                sh = shadow_verify_candidates_parallel(slot["messages"], [sc], timeout_s=2.5)[0]
                if sh.get("applicable"):
                    if sh.get("tests_passed"):
                        local_ev["shadow_pass"] = 1
                    elif not sh.get("compiled") or (sh.get("tests_ran") and not sh.get("tests_passed")):
                        # Wave S1: Zero-token SwarmChamber silicon patch mutator (< 300 ms, 0 LLM tokens!)
                        s1 = silicon_mutate_and_repair(slot["messages"], sc, sh, timeout_s=2.0)
                        local_ev["s1_ms"] = float(s1.get("wall_ms", 0.0))
                        if s1.get("repaired"):
                            sc = s1["candidate"]
                            local_ev["s1_repaired"] = 1
                            local_ev["shadow_pass"] = 1
                        elif slot["turns_used"] + 1 < max_turns:
                            # Queue targeted shadow-repair feedback for next batched wave!
                            slot["turns_used"] += 1
                            slot["pending_override_msgs"] = build_shadow_repair_messages(aug_msgs, sc, sh)
                            local_ev["shadow_rep_q"] = 1
                            return local_ev

                dec = pod.settle_4([sc["action_hash"]], [sc["score"]], [1 if sc["valid"] else 0], ticks=4)
                local_ev["rewind_err"] = int(dec["rewind_errors"])

                # Wave Z1 Premature-Stop Guard: if invalid prose stop before mutation/verify, queue recovery
                if (not sc["valid"]) and (not ledger["can_conclude"]) and (slot["turns_used"] + 1 < max_turns):
                    slot["turns_used"] += 1
                    slot["pending_override_msgs"] = build_tool_recovery_messages(aug_msgs, ledger=ledger)
                    local_ev["rec_q"] = 1
                    return local_ev

                clean = strip_internal_call_fields(sc["parsed"])
                reply_txt = format_winner_for_grader(clean)
                slot["turns_used"] += 1
                slot["cjk_leaks"] += count_cjk(reply_txt)
                calls = parse_tool_calls(reply_txt)
                slot["messages"].append({"role": "assistant", "content": reply_txt})

                if not calls:
                    slot["done"] = True
                    return local_ev

                tool_outs: list[str] = []
                for call in calls[:4]:
                    slot["total_tool_calls"] += 1
                    ok_ex, out_txt = execute_sandbox_tool(slot["wd"], call["name"], call["arguments"])
                    if ok_ex:
                        slot["valid_tool_calls"] += 1
                    tool_outs.append(f"[{call['name']}] {out_txt}")
                slot["messages"].append({"role": "tool", "content": "\n\n".join(tool_outs)})
                if slot["turns_used"] >= max_turns:
                    slot["done"] = True
                return local_ev

            with concurrent.futures.ThreadPoolExecutor(max_workers=k_now) as ex:
                evs = list(ex.map(_process_slot, range(k_now)))

            for ev in evs:
                stats["s2_total_gen_tokens"] += ev["gen_len"]
                stats["s1_silicon_repairs"] += ev["s1_repaired"]
                stats["s1_silicon_ms"] += ev["s1_ms"]
                stats["shadow_passes"] += ev["shadow_pass"]
                stats["shadow_repair_queued"] += ev["shadow_rep_q"]
                stats["tool_recoveries_queued"] += ev["rec_q"]
                stats["pod_rewind_errors"] += ev["rewind_err"]

            still_active: list[dict[str, Any]] = []
            for slot in active:
                if slot["done"]:
                    task = slot["task"]
                    verified, verify_msg = run_verify(task, slot["wd"])
                    shutil.rmtree(slot["td"], ignore_errors=True)
                    rec = {
                        "task_id": task["id"],
                        "category": task["category"],
                        "language": task["language"],
                        "passed": verified,
                        "tier_solved": "tier3_batched_q4" if verified else "tier3_failed",
                        "reward": 1.0 if (verified and slot["cjk_leaks"] == 0) else (0.75 if verified else 0.0),
                        "turns_used": slot["turns_used"],
                        "total_tool_calls": slot["total_tool_calls"],
                        "valid_tool_calls": slot["valid_tool_calls"],
                        "cjk_leaks": slot["cjk_leaks"],
                        "verify_msg": verify_msg[:300],
                    }
                    finished[task["id"]] = rec
                    sys.stderr.write(
                        f"[zenith-v3:T3] {len(finished)}/{len(tasks)} {task['id']} "
                        f"pass={verified} turns={slot['turns_used']} calls={slot['total_tool_calls']} "
                        f"s1_rep={stats['s1_silicon_repairs']} waves={stats['s2_batched_waves']}\n"
                    )
                    sys.stderr.flush()
                else:
                    still_active.append(slot)
            active = still_active
    finally:
        for slot in active:
            shutil.rmtree(slot["td"], ignore_errors=True)

    wall_s = time.perf_counter() - t0
    vram = read_gpu_vram_mib(sess.proc.pid)
    stats["tier3_wall_s"] = round(wall_s, 2)
    stats["s1_silicon_ms"] = round(stats["s1_silicon_ms"], 2)
    stats["s2_agg_tok_s"] = round(stats["s2_total_gen_tokens"] / max(stats["s2_total_decode_s"], 1e-6), 2)
    stats["tier3_engine_vram_gib"] = round(vram["engine_used_mib"] / 1024.0, 3) if vram["engine_used_mib"] > 0 else -1.0
    ordered = [finished[t["id"]] for t in tasks if t["id"] in finished]
    return ordered, stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--pack-file", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--v1-receipt", default=str(REPO_ROOT / "receipts" / "wave_v6_zenith85_ab_eval.json"))
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--batch-tasks", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=640)
    ap.add_argument("--q8-escalate-max", type=int, default=6)
    ap.add_argument("--vram-cache-mb", type=int, default=1100)
    args = ap.parse_args()

    pool = json.loads(Path(args.pool).read_text(encoding="utf-8"))
    eval_tasks = [t for t in pool["tasks"] if t["split"] == "eval"]
    task_by_id = {t["id"]: t for t in eval_tasks}

    v1_summary = {"arm_a_combined": 50.0, "arm_d_v1_combined": 66.67, "arm_d_v1_wall_s": 5414.5}
    v1_p = Path(args.v1_receipt)
    if v1_p.exists():
        v1 = json.loads(v1_p.read_text(encoding="utf-8"))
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
    t_all_0 = time.perf_counter()

    # --- Tier 3: Cross-Task MoE Batched Q4 (`RUN_MULTI_TASK B=4`) + S1 Mutator + S4 + S5 ---
    sess_t3 = MultiTaskQ4Session(
        Path(args.binary),
        Path(args.model_dir),
        Path(args.pack_file),
        batch_tasks=args.batch_tasks,
        vram_cache_mb=args.vram_cache_mb,
    )
    try:
        t3_results, t3_stats = run_tier3_batched_q4(
            eval_tasks,
            sess_t3,
            tok,
            pod,
            batch_tasks=args.batch_tasks,
            max_turns=args.max_turns,
            max_tokens=args.max_tokens,
            enable_thinking=True,
        )
    finally:
        sess_t3.close()

    # --- Tier 1 (Wave S3): Two-Speed Merlin Funnel Q8 Escalation ONLY on N3a=1 failing tasks ---
    failed_recs = [r for r in t3_results if not r["passed"]]
    escalate_ids = [r["task_id"] for r in failed_recs[: max(0, args.q8_escalate_max)]]
    q8_wall_s = 0.0
    q8_flipped = 0
    q8_vram_gib = -1.0
    q8_stats: dict[str, int] = {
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
    final_by_id = {r["task_id"]: dict(r) for r in t3_results}

    if escalate_ids:
        time.sleep(1.0)
        t_q8_0 = time.perf_counter()
        sess_q8 = ZenithV2Session(
            Path(args.binary),
            Path(args.model_dir),
            Path(args.pack_file),
            branches=2,
            vram_cache_mb=args.vram_cache_mb,
            q8_full=True,
            spec_draft_k=4,
        )
        try:
            for e_idx, tid in enumerate(escalate_ids, 1):
                ep = run_zenith_v2_episode(
                    task_by_id[tid],
                    sess_q8,
                    tok,
                    pod,
                    q8_stats,
                    branches=2,
                    max_turns=6,
                    max_tokens=640,
                    entropy_thresh=1.15,
                    enable_thinking=True,
                )
                sys.stderr.write(
                    f"[zenith-v3:T1-Q8] {e_idx}/{len(escalate_ids)} {tid} "
                    f"pass={ep['passed']} turns={ep['turns_used']} calls={ep['total_tool_calls']}\n"
                )
                sys.stderr.flush()
                if ep["passed"]:
                    q8_flipped += 1
                    final_by_id[tid] = {
                        "task_id": tid,
                        "category": ep["category"],
                        "language": ep["language"],
                        "passed": True,
                        "tier_solved": "tier1_q8_sc051_escalated",
                        "reward": ep["reward"],
                        "turns_used": ep["turns_used"],
                        "total_tool_calls": ep["total_tool_calls"],
                        "valid_tool_calls": ep["valid_tool_calls"],
                        "cjk_leaks": ep["cjk_leaks"],
                        "verify_msg": ep["verify_msg"][:300],
                    }
            vram_q8 = read_gpu_vram_mib(sess_q8.proc.pid)
            q8_vram_gib = round(vram_q8["engine_used_mib"] / 1024.0, 3) if vram_q8["engine_used_mib"] > 0 else -1.0
        finally:
            sess_q8.close()
        q8_wall_s = time.perf_counter() - t_q8_0

    total_wall_s = time.perf_counter() - t_all_0
    final_results = [final_by_id[t["id"]] for t in eval_tasks]
    swe_res = [r for r in final_results if r["category"] == "swe"]
    term_res = [r for r in final_results if r["category"] == "terminal"]
    swe_pass = sum(1 for r in swe_res if r["passed"])
    term_pass = sum(1 for r in term_res if r["passed"])
    swe_pct = round(100.0 * swe_pass / max(1, len(swe_res)), 2)
    term_pct = round(100.0 * term_pass / max(1, len(term_res)), 2)
    combined = round(0.5 * swe_pct + 0.5 * term_pct, 2)
    t3_pass_count = sum(1 for r in t3_results if r["passed"])
    tot_calls = sum(r["total_tool_calls"] for r in final_results)
    val_calls = sum(r["valid_tool_calls"] for r in final_results)
    tot_cjk = sum(r["cjk_leaks"] for r in final_results)
    mem = read_proc_mem_status()

    v1_comb = float(v1_summary["arm_d_v1_combined"])
    v1_wall = float(v1_summary["arm_d_v1_wall_s"])
    tier3_speedup_vs_v1 = round(v1_wall / max(float(t3_stats["tier3_wall_s"]), 1e-6), 3)
    speedup_vs_v1 = round(v1_wall / max(total_wall_s, 1e-6), 3)
    passed = (
        combined > v1_comb
        and tier3_speedup_vs_v1 >= 2.0
        and speedup_vs_v1 >= 1.5
        and tot_cjk == 0
        and mem["swap_kb"] == 0
        and t3_stats["pod_rewind_errors"] == 0
        and q8_stats["pod_rewind_errors"] == 0
    )

    receipt = {
        "wave": "S1-S5",
        "status": "PASS" if passed else "FAIL",
        "v1_reference": v1_summary,
        "summary": {
            "combined_index_50_50": combined,
            "swe_passed": swe_pass,
            "swe_total": len(swe_res),
            "swe_pct": swe_pct,
            "swe_ci95": list(wilson_ci95(swe_pass, len(swe_res))),
            "terminal_passed": term_pass,
            "terminal_total": len(term_res),
            "terminal_pct": term_pct,
            "terminal_ci95": list(wilson_ci95(term_pass, len(term_res))),
            "total_passed": swe_pass + term_pass,
            "total_tasks": len(final_results),
            "total_ci95": list(wilson_ci95(swe_pass + term_pass, len(final_results))),
            "tool_calls_total": tot_calls,
            "tool_calls_valid": val_calls,
            "tool_call_valid_pct": round(100.0 * val_calls / max(1, tot_calls), 2),
            "cjk_leaks": tot_cjk,
            "swap_kb": mem["swap_kb"],
            "lift_vs_arm_a_pts": round(combined - float(v1_summary["arm_a_combined"]), 2),
            "lift_vs_arm_d_v1_pts": round(combined - v1_comb, 2),
        },
        "timing_budget": {
            "T_tier3_batched_q4_s": t3_stats["tier3_wall_s"],
            "T_s1_silicon_mutator_s": round(t3_stats["s1_silicon_ms"] / 1000.0, 3),
            "T_tier1_q8_escalation_s": round(q8_wall_s, 2),
            "T_total_s": round(total_wall_s, 2),
            "speedup_vs_arm_d_v1": speedup_vs_v1,
        },
        "funnel_conservation": {
            "total_tasks": len(eval_tasks),
            "tier3_vacuum_exits_n3a0": t3_pass_count,
            "tier1_q8_escalated": len(escalate_ids),
            "tier1_q8_flipped_to_pass": q8_flipped,
            "q8_compute_saved_pct": round(100.0 * (len(eval_tasks) - len(escalate_ids)) / max(1, len(eval_tasks)), 2),
            "tier3_engine_vram_gib": t3_stats["tier3_engine_vram_gib"],
            "tier1_q8_engine_vram_gib": q8_vram_gib,
        },
        "tier3_stats": t3_stats,
        "tier1_q8_stats": q8_stats,
        "per_task": final_results,
    }
    Path(args.receipt).parent.mkdir(parents=True, exist_ok=True)
    Path(args.receipt).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": receipt["status"],
                "summary": receipt["summary"],
                "timing_budget": receipt["timing_budget"],
                "funnel_conservation": receipt["funnel_conservation"],
            },
            indent=2,
        )
    )
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
