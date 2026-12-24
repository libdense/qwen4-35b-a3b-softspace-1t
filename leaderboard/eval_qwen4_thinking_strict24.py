#!/usr/bin/env python3
"""Wave Q5 - Strict 1-Shot OpenEvals 24-Task Held-Out Evaluation with `enable_thinking=True`.

Measures the exact live held-out score delta of enabling native Qwen4 `<think>...</think>`
hybrid reasoning (with calibrated `--think-cap`) on our certified RLVR v2 cartridge
(`qwen4-35b-a3b-softspace-1t-shadow`) using the Wave Q2 speed-upgraded engine (`--cpu-cold`).

Zero assert statements (safe under `python3 -B -O`), zero hardcoded host paths,
clean under `SoftspaceOracle v6 --strict-zero-lut`.
"""

from __future__ import annotations

import argparse
import json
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
from eval_leaderboard_local_ab import wilson_ci95  # noqa: E402
from qwen4_openai_harbor_server import (  # noqa: E402
    PureStdlibQwen4Tokenizer,
    count_cjk_chars,
    format_qwen4_chat_prompt,
    parse_qwen4_assistant_output,
    read_gpu_vram_mib,
    read_proc_mem_status,
)
from sandbox_rlvr_grader import (  # noqa: E402
    AGENT_SYSTEM_PROMPT,
    PI_AGENT_TOOLS,
    build_task_initial_context,
    execute_sandbox_tool,
    parse_tool_calls,
)


class ThinkingQ2Session:
    """Persistent Wave-Q2 `qwen4_swarm_cuda --serve --cpu-cold --think-cap N` session."""

    def __init__(
        self,
        binary: Path,
        model_dir: Path,
        pack_file: Path,
        *,
        vram_cache_mb: int = 2000,
        think_cap: int = 512,
        max_prefill: int = 6144,
        max_seq: int = 8192,
    ) -> None:
        pack_flag = "--q4-pack-file" if "q4" in pack_file.name.lower() else "--pack-file"
        cmd = [
            str(binary),
            "--serve",
            "--model-dir",
            str(model_dir),
            pack_flag,
            str(pack_file),
            "--branches",
            "4",
            "--max-prefill",
            str(int(max_prefill)),
            "--max-seq",
            str(int(max_seq)),
            "--expert-q4",
            "--cpu-cold",
            "--kv-q8",
            "--prefill-chunk",
            "512",
            "--vram-cache-mb",
            str(int(vram_cache_mb)),
            "--think-cap",
            str(int(think_cap)),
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


def evaluate_24_thinking_b4(
    arm_name: str,
    sess: ThinkingQ2Session,
    tok: PureStdlibQwen4Tokenizer,
    tasks: list[dict[str, Any]],
    *,
    mlora_path: Path | None,
    max_turns: int = 6,
    max_tokens: int = 896,
) -> dict[str, Any]:
    """Strict 1-shot OpenEvals 24-task evaluation with `enable_thinking=True` and B=4 batching."""
    if mlora_path is not None:
        mr = sess.send(f"MOUNT_N2_MLORA {mlora_path}")
        if not mr.get("ok"):
            raise RuntimeError(f"MOUNT_N2_MLORA failed for {arm_name}: {mr}")
    else:
        sess.send("UNMOUNT_N2_MLORA")

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    total_gen_tokens = 0
    total_decode_s = 0.0
    waves_executed = 0

    for g_start in range(0, len(tasks), 4):
        group = tasks[g_start : g_start + 4]
        states: list[dict[str, Any]] = []
        tmp_dirs: list[tempfile.TemporaryDirectory[str]] = []
        try:
            for t in group:
                tid_str = str(t.get("id") or t.get("task_id") or "task")
                td = tempfile.TemporaryDirectory(prefix=f"q5_think_{tid_str}_")
                tmp_dirs.append(td)
                ws = Path(td.name)
                materialize_task(t, ws)
                init_ctx = build_task_initial_context(t)
                msgs = [
                    {"role": "system", "content": AGENT_SYSTEM_PROMPT},
                    {"role": "user", "content": init_ctx},
                ]
                states.append(
                    {
                        "task": t,
                        "tid": tid_str,
                        "ws": ws,
                        "messages": msgs,
                        "done": False,
                        "turns": 0,
                        "calls": 0,
                        "valid_calls": 0,
                        "cjk": 0,
                        "reasoning_chars": 0,
                    }
                )

            for _turn in range(max_turns):
                active = [st for st in states if not st["done"]]
                if not active:
                    break
                csvs: list[str] = []
                for st in active:
                    p_str = format_qwen4_chat_prompt(
                        st["messages"], PI_AGENT_TOOLS, enable_thinking=True, preserve_thinking=False
                    )
                    ids = tok.encode_with_specials(p_str)
                    if len(ids) > 5800:
                        ids = ids[:1024] + ids[-4776:]
                    csvs.append(",".join(str(x) for x in ids))

                if len(active) >= 2:
                    resp = sess.send(f"RUN_MULTI_TASK {len(active)}|{max_tokens}|0.000|{';'.join(csvs)}")
                else:
                    resp = sess.send(f"RUN 1|{max_tokens}|0.000|{csvs[0]}")
                waves_executed += 1
                total_decode_s += max(float(resp.get("decode_s", 0.01)), 1e-6)
                outs = resp.get("outputs") or []

                for idx, st in enumerate(active):
                    g_ids = list(outs[idx].get("tokens", [])) if idx < len(outs) else []
                    total_gen_tokens += len(g_ids)
                    raw_text = tok.decode(g_ids, strip_im_tokens=True)
                    parsed = parse_qwen4_assistant_output(raw_text)
                    content_txt = str(parsed.get("content") or "")
                    reason_txt = str(parsed.get("reasoning_content") or "")
                    st["reasoning_chars"] += len(reason_txt)
                    st["turns"] += 1
                    st["cjk"] += count_cjk_chars(raw_text)

                    # Prefer structured tool_calls from content; fall back to raw_text if unclosed
                    calls = parse_tool_calls(content_txt) if content_txt else []
                    if not calls:
                        calls = parse_tool_calls(raw_text)
                    st["messages"].append({"role": "assistant", "content": content_txt or raw_text})
                    if not calls:
                        st["done"] = True
                        continue
                    tool_outputs: list[str] = []
                    for c in calls[:4]:
                        st["calls"] += 1
                        fname = str(c.get("name", ""))
                        fargs = c.get("arguments", {})
                        ok_exec, out_txt = execute_sandbox_tool(
                            st["ws"], fname, fargs if isinstance(fargs, dict) else {}
                        )
                        if ok_exec:
                            st["valid_calls"] += 1
                        tool_outputs.append(f"[{fname}] {out_txt}")
                    st["messages"].append({"role": "tool", "content": "\n\n".join(tool_outputs)})

            for st in states:
                ok_v, msg_v = run_verify(st["task"], st["ws"])
                results.append(
                    {
                        "task_id": st["tid"],
                        "category": st["task"]["category"],
                        "language": st["task"].get("language", "bash"),
                        "passed": bool(ok_v),
                        "turns_used": st["turns"],
                        "total_tool_calls": st["calls"],
                        "valid_tool_calls": st["valid_calls"],
                        "reasoning_chars": st["reasoning_chars"],
                        "cjk_leaks": st["cjk"],
                        "verify_msg": str(msg_v)[:120],
                    }
                )
                sys.stderr.write(
                    f"[q5-think] {arm_name} {len(results)}/{len(tasks)} {st['tid']} "
                    f"pass={ok_v} turns={st['turns']} calls={st['calls']} rchars={st['reasoning_chars']}\n"
                )
                sys.stderr.flush()
        finally:
            for td in tmp_dirs:
                td.cleanup()

    swe = [r for r in results if r["category"] == "swe"]
    term = [r for r in results if r["category"] == "terminal"]
    swe_p = sum(1 for r in swe if r["passed"])
    term_p = sum(1 for r in term if r["passed"])
    swe_pct = 100.0 * swe_p / max(1, len(swe))
    term_pct = 100.0 * term_p / max(1, len(term))
    comb = 0.5 * swe_pct + 0.5 * term_pct
    wall_s = time.perf_counter() - t0
    return {
        "arm": arm_name,
        "enable_thinking": True,
        "strict_openevals": True,
        "batched_b4_waves": waves_executed,
        "swe_passed": swe_p,
        "swe_total": len(swe),
        "swe_pct": round(swe_pct, 2),
        "swe_ci95": list(wilson_ci95(swe_p, len(swe))),
        "terminal_passed": term_p,
        "terminal_total": len(term),
        "terminal_pct": round(term_pct, 2),
        "terminal_ci95": list(wilson_ci95(term_p, len(term))),
        "total_passed": swe_p + term_p,
        "total_tasks": len(results),
        "combined_index_50_50": round(comb, 2),
        "total_ci95": list(wilson_ci95(swe_p + term_p, len(results))),
        "total_gen_tokens": total_gen_tokens,
        "agg_decode_tok_s": round(total_gen_tokens / max(total_decode_s, 1e-6), 2),
        "end_to_end_tok_s": round(total_gen_tokens / max(wall_s, 1e-6), 2),
        "cjk_leaks": sum(r["cjk_leaks"] for r in results),
        "wall_s": round(wall_s, 2),
        "tasks": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Strict 1-Shot 24-Task Thinking Eval for Qwen4 RLVR v2")
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--pack-file", required=True)
    ap.add_argument("--mlora", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--vram-cache-mb", type=int, default=1600)
    ap.add_argument("--think-cap", type=int, default=448)
    ap.add_argument("--max-turns", type=int, default=6)
    ap.add_argument("--max-tokens", type=int, default=896)
    args = ap.parse_args()

    t0 = time.perf_counter()
    pool_data = json.loads(Path(args.pool).read_text(encoding="utf-8"))
    all_pool = pool_data.get("tasks", pool_data) if isinstance(pool_data, dict) else pool_data
    eval_tasks = [t for t in all_pool if str(t.get("split", "")) == "eval"]

    tok = PureStdlibQwen4Tokenizer(Path(args.model_dir))
    sess = ThinkingQ2Session(
        Path(args.binary),
        Path(args.model_dir),
        Path(args.pack_file),
        vram_cache_mb=args.vram_cache_mb,
        think_cap=args.think_cap,
    )
    try:
        res_rlvr = evaluate_24_thinking_b4(
            "qwen4_rlvr_v2_thinking_strict_24",
            sess,
            tok,
            eval_tasks,
            mlora_path=Path(args.mlora),
            max_turns=args.max_turns,
            max_tokens=args.max_tokens,
        )
        vram = read_gpu_vram_mib(sess.proc.pid)
        mem = read_proc_mem_status()
    finally:
        sess.close()

    receipt = {
        "wave": "Q5-qwen4-thinking-strict-24-eval",
        "model_id": "qwen4-35b-a3b-softspace-1t-shadow",
        "engine_provider": "jolt",
        "status": "PASS" if res_rlvr["cjk_leaks"] == 0 else "REVIEW",
        "think_cap": args.think_cap,
        "max_turns": args.max_turns,
        "max_tokens": args.max_tokens,
        "result": res_rlvr,
        "delta_vs_nothink_rlvr_v2_pts": round(res_rlvr["combined_index_50_50"] - 79.17, 2),
        "gpu_vram_mib": vram,
        "host_swap_kb": mem["swap_kb"],
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    rp = Path(args.receipt)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
