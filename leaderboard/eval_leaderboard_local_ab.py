#!/usr/bin/env python3
"""Wave LB5 - Controlled Live Local A/B Benchmark on Held-Out Multi-Language SWE & Terminal Suite.

Runs exact Pi 1.10.0-compatible multi-turn sandbox tool loops on RTX 3070 comparing:
  - Arm A (Baseline): qwen4-35b-a3b-softspace-1t (base weights, no mLoRA)
  - Arm B (Trained):  qwen4-35b-a3b-softspace-1t + qwen4_agent_unified.mlora.hwm1

Evaluates all 24 strictly held-out tasks (12 multi-language SWE across Python, JS/Node,
Go, Rust, C11 + 12 Linux Terminal tasks), computing OpenEvals's exact 50/50 index,
Wilson 95% confidence intervals, tool-call validity, CJK leaks, GPU VRAM, and Swap.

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


class EvalLiveSession:
    def __init__(self, binary: Path, model_dir: Path, pack_file: Path, vram_cache_mb: int = 1400) -> None:
        cmd = [
            str(binary),
            "--serve",
            "--model-dir",
            str(model_dir),
            "--pack-file",
            str(pack_file),
            "--branches",
            "1",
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


def evaluate_arm(
    arm_name: str,
    sess: EvalLiveSession,
    tok: PureStdlibQwen4Tokenizer,
    tasks: list[dict[str, Any]],
    *,
    mlora_path: Path | None,
    max_turns: int,
    max_tokens: int,
) -> dict[str, Any]:
    if mlora_path is not None:
        r = sess.send(f"MOUNT_N2_MLORA {mlora_path}")
        if not r.get("ok"):
            raise RuntimeError(f"MOUNT_N2_MLORA failed: {r}")
    else:
        sess.send("UNMOUNT_N2_MLORA")

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    total_gen_toks = 0
    total_decode_s = 0.0

    for task in tasks:
        def _step_fn(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> str:
            nonlocal total_gen_toks, total_decode_s
            prompt_str = format_qwen4_chat_prompt(
                messages,
                tools,
                enable_thinking=False,
                preserve_thinking=False,
            )
            ids = tok.encode_with_specials(prompt_str)
            if len(ids) > 5400:
                ids = ids[:1024] + ids[-4376:]
            csv = ",".join(str(t) for t in ids)
            resp = sess.send(f"RUN 1|{max_tokens}|0.000|{csv}")
            gen_ids = list((resp.get("outputs") or [{}])[0].get("tokens", []))
            total_gen_toks += len(gen_ids)
            total_decode_s += max(float(resp.get("decode_s", 0.01)), 1e-6)
            return tok.decode(gen_ids, strip_im_tokens=True)

        ep = grade_single_episode(task, _step_fn, max_turns=max_turns)
        sys.stderr.write(
            f"[ab-eval] {arm_name} {len(results) + 1}/{len(tasks)} {ep['task_id']} "
            f"pass={ep['passed']} turns={ep['turns_used']} calls={ep['total_tool_calls']}\n"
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

    dt = time.perf_counter() - t0
    vram = read_gpu_vram_mib(sess.proc.pid)
    mem = read_proc_mem_status()

    swe_res = [r for r in results if r["category"] == "swe"]
    term_res = [r for r in results if r["category"] == "terminal"]
    swe_pass = sum(1 for r in swe_res if r["passed"])
    term_pass = sum(1 for r in term_res if r["passed"])
    swe_pct = (100.0 * swe_pass / len(swe_res)) if swe_res else 0.0
    term_pct = (100.0 * term_pass / len(term_res)) if term_res else 0.0
    combined_index = 0.5 * swe_pct + 0.5 * term_pct

    tot_calls = sum(r["total_tool_calls"] for r in results)
    val_calls = sum(r["valid_tool_calls"] for r in results)
    tot_cjk = sum(r["cjk_leaks"] for r in results)

    return {
        "arm": arm_name,
        "mlora_mounted": mlora_path is not None,
        "swe_passed": swe_pass,
        "swe_total": len(swe_res),
        "swe_pct": round(swe_pct, 2),
        "swe_ci95": list(wilson_ci95(swe_pass, len(swe_res))),
        "terminal_passed": term_pass,
        "terminal_total": len(term_res),
        "terminal_pct": round(term_pct, 2),
        "terminal_ci95": list(wilson_ci95(term_pass, len(term_res))),
        "combined_index_50_50": round(combined_index, 2),
        "total_passed": swe_pass + term_pass,
        "total_tasks": len(results),
        "total_ci95": list(wilson_ci95(swe_pass + term_pass, len(results))),
        "tool_calls_total": tot_calls,
        "tool_calls_valid": val_calls,
        "tool_call_valid_pct": round((100.0 * val_calls / tot_calls) if tot_calls else 0.0, 2),
        "cjk_leaks": tot_cjk,
        "mean_decode_tok_s": round(total_gen_toks / max(total_decode_s, 1e-6), 2),
        "engine_vram_gib": round(vram["engine_used_mib"] / 1024.0, 3) if vram["engine_used_mib"] > 0 else -1.0,
        "total_gpu_vram_gib": round(vram["total_used_mib"] / 1024.0, 3) if vram["total_used_mib"] > 0 else -1.0,
        "swap_kb": mem["swap_kb"],
        "wall_s": round(dt, 2),
        "per_task": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--pack-file", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--mlora", required=True)
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--max-turns", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=384)
    args = ap.parse_args()

    pool = json.loads(Path(args.pool).read_text(encoding="utf-8"))["tasks"]
    eval_tasks = [t for t in pool if t["split"] == "eval"]

    tok = PureStdlibQwen4Tokenizer(Path(args.model_dir))
    sess = EvalLiveSession(Path(args.binary), Path(args.model_dir), Path(args.pack_file))
    try:
        arm_a = evaluate_arm(
            "base_qwen4_softspace_1t",
            sess,
            tok,
            eval_tasks,
            mlora_path=None,
            max_turns=args.max_turns,
            max_tokens=args.max_tokens,
        )
        arm_b = evaluate_arm(
            "qwen4_softspace_1t_plus_sc049_agent_unified",
            sess,
            tok,
            eval_tasks,
            mlora_path=Path(args.mlora),
            max_turns=args.max_turns,
            max_tokens=args.max_tokens,
        )
    finally:
        sess.close()

    delta_swe = round(arm_b["swe_pct"] - arm_a["swe_pct"], 2)
    delta_term = round(arm_b["terminal_pct"] - arm_a["terminal_pct"], 2)
    delta_idx = round(arm_b["combined_index_50_50"] - arm_a["combined_index_50_50"], 2)

    # Non-regression + hardware gate
    vram_ok = arm_b["engine_vram_gib"] < 0 or arm_b["engine_vram_gib"] <= 6.36
    swap_ok = arm_a["swap_kb"] == 0 and arm_b["swap_kb"] == 0
    non_regression = delta_idx >= 0.0 and arm_b["cjk_leaks"] <= arm_a["cjk_leaks"]

    receipt = {
        "wave": "LB5",
        "status": "PASS" if (vram_ok and swap_ok and non_regression) else "REVIEW",
        "eval_tasks_count": len(eval_tasks),
        "arm_a_baseline": arm_a,
        "arm_b_trained": arm_b,
        "ab_delta": {
            "swe_pct_delta": delta_swe,
            "terminal_pct_delta": delta_term,
            "combined_index_delta": delta_idx,
            "non_regression_pass": non_regression,
            "vram_envelope_pass": vram_ok,
            "zero_swap_pass": swap_ok,
        },
    }
    rec_p = Path(args.receipt)
    rec_p.parent.mkdir(parents=True, exist_ok=True)
    rec_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "wave": receipt["wave"],
                "status": receipt["status"],
                "arm_a_index": arm_a["combined_index_50_50"],
                "arm_b_index": arm_b["combined_index_50_50"],
                "delta": receipt["ab_delta"],
            },
            indent=2,
        )
    )
    return 0 if (vram_ok and swap_ok) else 1


if __name__ == "__main__":
    raise SystemExit(main())
