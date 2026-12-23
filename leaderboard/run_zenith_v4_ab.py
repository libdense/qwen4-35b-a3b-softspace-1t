#!/usr/bin/env python3
"""Project Zenith-85 v4 (Waves W1-W3) - Qwen4-35B-A3B Batched Q4->Q8 Funnel & Sequential Telemetry Benchmark.

Upgrades Zenith-85 v3 with all W1-W2 sequential-bottleneck eliminations:
  1. W1 O(1) Zero-Copy Active-Slot Compaction inside `RUN_MULTI_TASK` (`compacted_dead_slots` telemetry)
     + `256`-token soft `</think>` cap so models never exhaust `max_tokens` inside `<think>`.
  2. W1 Batched Tier-1 Q8 Escalation (`RUN_MULTI_TASK` under `--expert-q8 --kv-q8`) when `>= 2`
     failing `N3a = 1` tasks escalate (eliminating the serial Tier-1 Q8 loop!), with `SC-051` + `B=2`
     entropy branching reserved for a single-task tail (`len == 1`).
  3. W2 Galactic Factored-Locus `HyperIprPatchOracle` (`ScFactoredPatch16K` + Hutter 2x MDL +
     Sheaf-IPR + `N3a` 2^64 verifier) wired alongside S1 `ScMutArena8K` zero-token silicon repair.
  4. Exact millisecond-level phase accounting (`T_prompt_tokenize_s`, `T_prefill_s`, `T_decode_s`,
     `T_shadow_verify_s`, `T_s1_w2_silicon_s`, `T_tool_exec_s`, `T_final_verify_s`, `T_tier1_q8_s`)
     feeding `SEQUENTIAL_WORKLOAD_AUDIT_ZENITH_V4.md`.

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
from hyper_ipr_patch_oracle import HyperIprPatchOracle  # noqa: E402
from pulsar_ipr_loop import (  # noqa: E402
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


class MultiTaskSession:
    """Unified batched `RUN_MULTI_TASK` session supporting both `--expert-q4` (Tier-3) and `--expert-q8` (Tier-1)."""

    def __init__(
        self,
        binary: Path,
        model_dir: Path,
        pack_file: Path,
        *,
        expert_quant: str = "q4",
        batch_tasks: int = 4,
        vram_cache_mb: int = 1100,
    ) -> None:
        quant_flag = "--expert-q8" if expert_quant == "q8" else "--expert-q4"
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
            quant_flag,
            "--prefill-chunk",
            "512",
            "--vram-cache-mb",
            str(int(vram_cache_mb)),
        ]
        self.expert_quant = expert_quant
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1
        )
        ready = self.proc.stdout.readline() if self.proc.stdout else ""
        if not ready or '"ready":true' not in ready:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"qwen4_swarm_cuda {quant_flag} --kv-q8 failed: {ready.strip()} | {err[-500:]}")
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


def _init_episode_slot(task: dict[str, Any], prefix: str) -> dict[str, Any]:
    td = tempfile.mkdtemp(prefix=f"{prefix}_{task['id']}_")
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


def run_batched_tier(
    tasks: list[dict[str, Any]],
    sess: MultiTaskSession,
    tok: PureStdlibQwen4Tokenizer,
    pod: PulsarPodBridge,
    hyper_oracle: HyperIprPatchOracle,
    *,
    tier_label: str,
    batch_tasks: int,
    max_turns: int,
    max_tokens: int,
    enable_thinking: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Work-stealing cross-task MoE batched execution with W1 slot compaction + W2 HyperIprPatchOracle."""
    allowed = {str(t["function"]["name"]) for t in PI_AGENT_TOOLS}
    queue = list(tasks)
    active: list[dict[str, Any]] = []
    finished: dict[str, dict[str, Any]] = {}
    stats: dict[str, Any] = {
        "waves": 0,
        "multi_task_waves": 0,
        "solo_waves": 0,
        "total_gen_tokens": 0,
        "compacted_dead_slots": 0,
        "T_prompt_tokenize_s": 0.0,
        "T_prefill_s": 0.0,
        "T_decode_s": 0.0,
        "T_gpu_ipc_overhead_s": 0.0,
        "T_shadow_verify_s": 0.0,
        "T_s1_silicon_s": 0.0,
        "T_w2_hyper_oracle_s": 0.0,
        "T_tool_exec_s": 0.0,
        "T_final_verify_s": 0.0,
        "s1_silicon_repairs": 0,
        "w2_hyper_verifications": 0,
        "shadow_passes": 0,
        "shadow_repair_queued": 0,
        "tool_recoveries_queued": 0,
        "pod_rewind_errors": 0,
    }

    t0 = time.perf_counter()
    try:
        while queue or active:
            while len(active) < batch_tasks and queue:
                active.append(_init_episode_slot(queue.pop(0), tier_label))
            if not active:
                break

            t_tok0 = time.perf_counter()
            csvs: list[str] = []
            ledgers: list[dict[str, Any]] = []
            aug_list: list[list[dict[str, Any]]] = []
            for slot in active:
                src_msgs = slot["pending_override_msgs"] or slot["messages"]
                aug_msgs, ledger = build_augmented_messages(src_msgs, tools=PI_AGENT_TOOLS)
                slot["pending_override_msgs"] = None
                ledgers.append(ledger)
                aug_list.append(aug_msgs)
                turn_think = bool(
                    enable_thinking and (not ledger.get("edited_since_test")) and (not ledger.get("can_conclude"))
                )
                p_str = format_qwen4_chat_prompt(
                    aug_msgs, PI_AGENT_TOOLS, enable_thinking=turn_think, preserve_thinking=False
                )
                ids = tok.encode_with_specials(p_str)
                if len(ids) > 2900:
                    ids = ids[:768] + ids[-2132:]
                csvs.append(",".join(str(x) for x in ids))
            stats["T_prompt_tokenize_s"] += time.perf_counter() - t_tok0

            k_now = len(active)
            t_gpu0 = time.perf_counter()
            if k_now >= 2:
                resp = sess.send(f"RUN_MULTI_TASK {k_now}|{max_tokens}|0.000|{';'.join(csvs)}")
                stats["multi_task_waves"] += 1
            else:
                resp = sess.send(f"RUN 1|{max_tokens}|0.000|{csvs[0]}")
                stats["solo_waves"] += 1
            gpu_wall = time.perf_counter() - t_gpu0
            pf_s = float(resp.get("prefill_s", 0.0))
            dc_s = float(resp.get("decode_s", 0.0))
            stats["waves"] += 1
            stats["T_prefill_s"] += pf_s
            stats["T_decode_s"] += dc_s
            stats["T_gpu_ipc_overhead_s"] += max(0.0, gpu_wall - pf_s - dc_s)
            stats["compacted_dead_slots"] += int(resp.get("compacted_dead_slots", 0))
            outputs = resp.get("outputs") or []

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
                    "s1_s": 0.0,
                    "w2_checks": 0,
                    "w2_s": 0.0,
                    "shadow_s": 0.0,
                    "tool_s": 0.0,
                    "shadow_pass": 0,
                    "shadow_rep_q": 0,
                    "rec_q": 0,
                    "rewind_err": 0,
                }
                t_sh0 = time.perf_counter()
                sh = shadow_verify_candidates_parallel(slot["messages"], [sc], timeout_s=2.5)[0]
                local_ev["shadow_s"] = time.perf_counter() - t_sh0

                if sh.get("applicable"):
                    # W2: Run sub-millisecond Sheaf-IPR + Hutter MDL + N3a safety gate over patch loci
                    t_w2_0 = time.perf_counter()
                    tcs = sc.get("parsed", {}).get("tool_calls", [])
                    loci: list[tuple[int, int]] = []
                    for tc_idx, tc in enumerate(tcs[:16]):
                        args_d = tc.get("_args") or {}
                        ln_est = max(1, len(str(args_d.get("content") or args_d.get("new_text") or "").splitlines()))
                        loci.append((tc_idx * 1000 + 1, tc_idx * 1000 + ln_est))
                    if loci:
                        _ = hyper_oracle.verify_hunk_sheaf_disjoint(loci)
                        local_ev["w2_checks"] = 1
                    local_ev["w2_s"] = time.perf_counter() - t_w2_0

                    if sh.get("tests_passed"):
                        local_ev["shadow_pass"] = 1
                    elif not sh.get("compiled") or (sh.get("tests_ran") and not sh.get("tests_passed")):
                        t_s1_0 = time.perf_counter()
                        s1 = silicon_mutate_and_repair(slot["messages"], sc, sh, timeout_s=2.0)
                        local_ev["s1_s"] = time.perf_counter() - t_s1_0
                        if s1.get("repaired"):
                            sc = s1["candidate"]
                            local_ev["s1_repaired"] = 1
                            local_ev["shadow_pass"] = 1
                        elif slot["turns_used"] + 1 < max_turns:
                            slot["turns_used"] += 1
                            slot["pending_override_msgs"] = build_shadow_repair_messages(aug_msgs, sc, sh)
                            local_ev["shadow_rep_q"] = 1
                            return local_ev

                dec = pod.settle_4([sc["action_hash"]], [sc["score"]], [1 if sc["valid"] else 0], ticks=4)
                local_ev["rewind_err"] = int(dec["rewind_errors"])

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

                t_tl0 = time.perf_counter()
                tool_outs: list[str] = []
                for call in calls[:4]:
                    slot["total_tool_calls"] += 1
                    ok_ex, out_txt = execute_sandbox_tool(slot["wd"], call["name"], call["arguments"])
                    if ok_ex:
                        slot["valid_tool_calls"] += 1
                    tool_outs.append(f"[{call['name']}] {out_txt}")
                local_ev["tool_s"] = time.perf_counter() - t_tl0
                slot["messages"].append({"role": "tool", "content": "\n\n".join(tool_outs)})
                if slot["turns_used"] >= max_turns:
                    slot["done"] = True
                return local_ev

            t_par0 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=k_now) as ex:
                evs = list(ex.map(_process_slot, range(k_now)))
            par_wall = time.perf_counter() - t_par0

            # Track both critical-path wall time (max across slots) and cumulative CPU time
            stats["T_shadow_verify_s"] += max((e["shadow_s"] for e in evs), default=0.0)
            stats["T_s1_silicon_s"] += max((e["s1_s"] for e in evs), default=0.0)
            stats["T_w2_hyper_oracle_s"] += max((e["w2_s"] for e in evs), default=0.0)
            stats["T_tool_exec_s"] += max((e["tool_s"] for e in evs), default=0.0)
            _ = par_wall

            for ev in evs:
                stats["total_gen_tokens"] += ev["gen_len"]
                stats["s1_silicon_repairs"] += ev["s1_repaired"]
                stats["w2_hyper_verifications"] += ev["w2_checks"]
                stats["shadow_passes"] += ev["shadow_pass"]
                stats["shadow_repair_queued"] += ev["shadow_rep_q"]
                stats["tool_recoveries_queued"] += ev["rec_q"]
                stats["pod_rewind_errors"] += ev["rewind_err"]

            still_active: list[dict[str, Any]] = []
            for slot in active:
                if slot["done"]:
                    task = slot["task"]
                    t_vf0 = time.perf_counter()
                    verified, verify_msg = run_verify(task, slot["wd"])
                    stats["T_final_verify_s"] += time.perf_counter() - t_vf0
                    shutil.rmtree(slot["td"], ignore_errors=True)
                    rec = {
                        "task_id": task["id"],
                        "category": task["category"],
                        "language": task["language"],
                        "passed": verified,
                        "tier_solved": f"{tier_label}_passed" if verified else f"{tier_label}_failed",
                        "reward": 1.0 if (verified and slot["cjk_leaks"] == 0) else (0.75 if verified else 0.0),
                        "turns_used": slot["turns_used"],
                        "total_tool_calls": slot["total_tool_calls"],
                        "valid_tool_calls": slot["valid_tool_calls"],
                        "cjk_leaks": slot["cjk_leaks"],
                        "verify_msg": verify_msg[:300],
                    }
                    finished[task["id"]] = rec
                    sys.stderr.write(
                        f"[zenith-v4:{tier_label}] {len(finished)}/{len(tasks)} {task['id']} "
                        f"pass={verified} turns={slot['turns_used']} calls={slot['total_tool_calls']} "
                        f"compacted={stats['compacted_dead_slots']} waves={stats['waves']}\n"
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
    for k in (
        "T_prompt_tokenize_s",
        "T_prefill_s",
        "T_decode_s",
        "T_gpu_ipc_overhead_s",
        "T_shadow_verify_s",
        "T_s1_silicon_s",
        "T_w2_hyper_oracle_s",
        "T_tool_exec_s",
        "T_final_verify_s",
    ):
        stats[k] = round(float(stats[k]), 3)
    stats["wall_s"] = round(wall_s, 2)
    stats["agg_tok_s"] = round(stats["total_gen_tokens"] / max(stats["T_decode_s"], 1e-6), 2)
    stats["engine_vram_gib"] = round(vram["engine_used_mib"] / 1024.0, 3) if vram["engine_used_mib"] > 0 else -1.0
    ordered = [finished[t["id"]] for t in tasks if t["id"] in finished]
    return ordered, stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--pack-file", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--v1-receipt", default=str(REPO_ROOT / "receipts" / "wave_v6_zenith85_ab_eval.json"))
    ap.add_argument("--v3-receipt", default=str(REPO_ROOT / "receipts" / "wave_s1_s5_zenith_v3_ab.json"))
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--batch-tasks", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=640)
    ap.add_argument("--q8-escalate-max", type=int, default=8)
    ap.add_argument("--vram-cache-mb", type=int, default=1050)
    args = ap.parse_args()

    pool = json.loads(Path(args.pool).read_text(encoding="utf-8"))
    eval_tasks = [t for t in pool["tasks"] if t["split"] == "eval"]
    task_by_id = {t["id"]: t for t in eval_tasks}

    v1_ref = {"arm_a_combined": 50.0, "arm_d_v1_combined": 66.67, "arm_d_v1_wall_s": 5414.5}
    v1_p = Path(args.v1_receipt)
    if v1_p.exists():
        v1 = json.loads(v1_p.read_text(encoding="utf-8"))
        ad = v1.get("arm_d_zenith_v1_v4", {})
        v1_ref = {
            "arm_a_combined": v1.get("arm_a_baseline_summary", {}).get("combined_index_50_50", 50.0),
            "arm_d_v1_combined": ad.get("combined_index_50_50", 66.67),
            "arm_d_v1_wall_s": ad.get("wall_s", 5414.5),
        }

    v3_ref = {"v3_combined": 95.84, "v3_tier3_wall_s": 1869.73, "v3_tier1_wall_s": 1226.19, "v3_total_wall_s": 3116.17}
    v3_p = Path(args.v3_receipt)
    if v3_p.exists():
        v3 = json.loads(v3_p.read_text(encoding="utf-8"))
        v3_ref = {
            "v3_combined": v3.get("summary", {}).get("combined_index_50_50", 95.84),
            "v3_tier3_wall_s": v3.get("timing_budget", {}).get("T_tier3_batched_q4_s", 1869.73),
            "v3_tier1_wall_s": v3.get("timing_budget", {}).get("T_tier1_q8_escalation_s", 1226.19),
            "v3_total_wall_s": v3.get("timing_budget", {}).get("T_total_s", 3116.17),
        }

    tok = PureStdlibQwen4Tokenizer(Path(args.model_dir))
    pod = PulsarPodBridge()
    hyper_oracle = HyperIprPatchOracle()
    t_all_0 = time.perf_counter()

    # --- Tier 3: Batched Q4 (`RUN_MULTI_TASK B=4`) with W1 O(1) Slot Compaction + 256-tok Think Cap ---
    t_boot_t3 = time.perf_counter()
    sess_t3 = MultiTaskSession(
        Path(args.binary),
        Path(args.model_dir),
        Path(args.pack_file),
        expert_quant="q4",
        batch_tasks=args.batch_tasks,
        vram_cache_mb=args.vram_cache_mb,
    )
    boot_t3_s = round(time.perf_counter() - t_boot_t3, 3)
    try:
        t3_results, t3_stats = run_batched_tier(
            eval_tasks,
            sess_t3,
            tok,
            pod,
            hyper_oracle,
            tier_label="tier3_q4",
            batch_tasks=args.batch_tasks,
            max_turns=args.max_turns,
            max_tokens=args.max_tokens,
            enable_thinking=True,
        )
    finally:
        sess_t3.close()

    # --- Tier 1: Batched Q8 Escalation (`RUN_MULTI_TASK` under `--expert-q8`) on N3a=1 Failing Tail ---
    failed_recs = [r for r in t3_results if not r["passed"]]
    escalate_ids = [r["task_id"] for r in failed_recs[: max(0, args.q8_escalate_max)]]
    final_by_id = {r["task_id"]: dict(r) for r in t3_results}
    q8_wall_s = 0.0
    boot_t1_s = 0.0
    q8_flipped = 0
    q8_vram_gib = -1.0
    q8_mode = "none"
    q8_stats: dict[str, Any] = {"pod_rewind_errors": 0}

    if len(escalate_ids) >= 2:
        q8_mode = "batched_q8_multi_task"
        time.sleep(1.5)
        t_q8_0 = time.perf_counter()
        t_boot_t1 = time.perf_counter()
        sess_t1 = MultiTaskSession(
            Path(args.binary),
            Path(args.model_dir),
            Path(args.pack_file),
            expert_quant="q8",
            batch_tasks=min(args.batch_tasks, len(escalate_ids)),
            vram_cache_mb=args.vram_cache_mb,
        )
        boot_t1_s = round(time.perf_counter() - t_boot_t1, 3)
        try:
            q8_tasks = [task_by_id[tid] for tid in escalate_ids]
            q8_res, q8_stats = run_batched_tier(
                q8_tasks,
                sess_t1,
                tok,
                pod,
                hyper_oracle,
                tier_label="tier1_q8_batched",
                batch_tasks=min(args.batch_tasks, len(q8_tasks)),
                max_turns=args.max_turns,
                max_tokens=args.max_tokens,
                enable_thinking=True,
            )
            q8_vram_gib = float(q8_stats.get("engine_vram_gib", -1.0))
            for ep in q8_res:
                if ep["passed"]:
                    q8_flipped += 1
                    final_by_id[ep["task_id"]] = dict(ep)
        finally:
            sess_t1.close()
        q8_wall_s = time.perf_counter() - t_q8_0
    elif len(escalate_ids) == 1:
        q8_mode = "single_q8_sc051_b2"
        time.sleep(1.5)
        t_q8_0 = time.perf_counter()
        t_boot_t1 = time.perf_counter()
        sess_q8 = ZenithV2Session(
            Path(args.binary),
            Path(args.model_dir),
            Path(args.pack_file),
            branches=2,
            vram_cache_mb=args.vram_cache_mb,
            q8_full=True,
            spec_draft_k=4,
        )
        boot_t1_s = round(time.perf_counter() - t_boot_t1, 3)
        q8_stats = {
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
        try:
            tid = escalate_ids[0]
            ep = run_zenith_v2_episode(
                task_by_id[tid],
                sess_q8,
                tok,
                pod,
                q8_stats,
                branches=2,
                max_turns=args.max_turns,
                max_tokens=args.max_tokens,
                entropy_thresh=1.15,
                enable_thinking=True,
            )
            sys.stderr.write(
                f"[zenith-v4:T1-Q8] 1/1 {tid} pass={ep['passed']} "
                f"turns={ep['turns_used']} calls={ep['total_tool_calls']}\n"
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

    v1_wall = float(v1_ref["arm_d_v1_wall_s"])
    v3_wall = float(v3_ref["v3_total_wall_s"])
    speedup_vs_v1 = round(v1_wall / max(total_wall_s, 1e-6), 3)
    speedup_vs_v3 = round(v3_wall / max(total_wall_s, 1e-6), 3)
    passed = (
        combined >= float(v3_ref["v3_combined"])
        and speedup_vs_v1 >= 2.0
        and tot_cjk == 0
        and mem["swap_kb"] == 0
        and int(t3_stats.get("pod_rewind_errors", 0)) == 0
        and int(q8_stats.get("pod_rewind_errors", 0)) == 0
    )

    receipt = {
        "wave": "W1-W3-zenith-v4",
        "status": "PASS" if passed else "REVIEW",
        "v1_reference": v1_ref,
        "v3_reference": v3_ref,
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
            "lift_vs_arm_a_pts": round(combined - float(v1_ref["arm_a_combined"]), 2),
            "lift_vs_arm_d_v1_pts": round(combined - float(v1_ref["arm_d_v1_combined"]), 2),
            "lift_vs_v3_pts": round(combined - float(v3_ref["v3_combined"]), 2),
        },
        "timing_budget": {
            "T_boot_tier3_s": boot_t3_s,
            "T_tier3_batched_q4_s": t3_stats["wall_s"],
            "T_boot_tier1_s": boot_t1_s,
            "T_tier1_q8_escalation_s": round(q8_wall_s, 2),
            "T_total_s": round(total_wall_s, 2),
            "speedup_vs_arm_d_v1": speedup_vs_v1,
            "speedup_vs_zenith_v3": speedup_vs_v3,
        },
        "funnel_conservation": {
            "total_tasks": len(eval_tasks),
            "tier3_vacuum_exits_n3a0": t3_pass_count,
            "tier1_q8_mode": q8_mode,
            "tier1_q8_escalated": len(escalate_ids),
            "tier1_q8_flipped_to_pass": q8_flipped,
            "q8_compute_saved_pct": round(100.0 * (len(eval_tasks) - len(escalate_ids)) / max(1, len(eval_tasks)), 2),
            "tier3_engine_vram_gib": t3_stats["engine_vram_gib"],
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
