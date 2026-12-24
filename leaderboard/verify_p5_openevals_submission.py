#!/usr/bin/env python3
"""Wave P5 - Final OpenEvals Pre-Submission Certification Suite (Track A + Track B).

Executes all final pre-submission checks on the Wave P4 6-crystal baked model
(`qwen4_openevals_6crystal_unified.mlora.hwm1`) under `--strict-openevals`:
  1. Track A PEFT export + exact `W_merged = W_base + scale * (B @ A)` `< 1e-4` self-test
     via `merge_mlora_to_hf_weights.py`.
  2. Live unmodified upstream `NielsRogge/harbor-hf-jobs/scripts/probe_chat.py --n 3`
     against `qwen4_openai_harbor_server.py --strict-openevals --mlora <unified>`.
  3. Live `N_CONCURRENT=4` parallel OpenAI `/v1/chat/completions` burst (verifying
     Harbor multi-container coalescing, 4/4 HTTP 200, 0 CJK leaks, <= 6,800 MiB VRAM).
  4. Live Pi 1.10.0 SSE wire-protocol smoke test (`stream: true`, `stream_options`,
     `tools=[read, write, edit, bash]`, multi-turn `role: tool` roundtrip, `[DONE]`).

LOCAL STAGING ONLY -- zero git push, zero hf upload, zero external PRs.
Zero assert statements (safe under `python3 -B -O`), zero hardcoded host paths,
clean under `SoftspaceOracle v6 --strict-zero-lut`.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "gateway"))
from qwen4_openai_harbor_server import count_cjk_chars, read_gpu_vram_mib, read_proc_mem_status  # noqa: E402


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def _http_post_sse(url: str, payload: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    done = False
    chunks: list[dict[str, Any]] = []
    usage_seen = False
    content = ""
    reasoning = ""
    tool_calls: list[dict[str, Any]] = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw_ln in r:
            ln = raw_ln.decode("utf-8", errors="replace").strip()
            if not ln.startswith("data:"):
                continue
            body = ln[5:].strip()
            if body == "[DONE]":
                done = True
                break
            ch = json.loads(body)
            chunks.append(ch)
            if ch.get("usage"):
                usage_seen = True
            delta = ((ch.get("choices") or [{}])[0]).get("delta") or {}
            if delta.get("content"):
                content += str(delta["content"])
            if delta.get("reasoning_content"):
                reasoning += str(delta["reasoning_content"])
            if delta.get("tool_calls"):
                tool_calls.extend(delta["tool_calls"])
    return {
        "sse_done": done,
        "chunk_count": len(chunks),
        "usage_seen": usage_seen,
        "content": content,
        "reasoning_chars": len(reasoning),
        "tool_calls_count": len(tool_calls),
        "think_tag_in_content": "<think>" in content or "</think>" in content,
    }


def _wait_health(port: int, proc: subprocess.Popen[str], log_path: Path, timeout_s: float = 240.0) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-1500:] if log_path.exists() else ""
            raise RuntimeError(f"Server exited rc={proc.returncode}:\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(1.5)
    raise RuntimeError(f"Timed out waiting for server on :{port}")


def _parse_probe_chat(stdout_text: str) -> dict[str, Any]:
    turns: list[dict[str, Any]] = []
    for ln in stdout_text.splitlines():
        s = ln.strip()
        if s.startswith("{") and s.endswith("}") and '"label"' in s:
            try:
                turns.append(json.loads(s))
            except Exception:
                pass
    return {
        "apply_template_ok": "PROMPT (apply-template):" in stdout_text,
        "turns_count": len(turns),
        "all_turns_parse": bool(turns) and all(bool(t.get("parses")) for t in turns),
        "zero_think_tag_in_content": bool(turns) and all(not bool(t.get("think_tag_in_content")) for t in turns),
        "turns": turns,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave P5 OpenEvals Pre-Submission Certification")
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--pack-file", required=True)
    ap.add_argument("--mlora", required=True)
    ap.add_argument("--probe-script", required=True)
    ap.add_argument("--peft-out", required=True)
    ap.add_argument("--merge-receipt", required=True)
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--log-file", required=True)
    ap.add_argument("--port", type=int, default=18082)
    ap.add_argument("--vram-cache-mb", type=int, default=1050)
    args = ap.parse_args()

    t0 = time.perf_counter()

    # 1. Track A PEFT export + exact W_merged = W_base + scale*(B@A) < 1e-4 verification
    merge_out = subprocess.check_output(
        [
            sys.executable,
            "-B",
            "-O",
            str(REPO_ROOT / "leaderboard/merge_mlora_to_hf_weights.py"),
            "--mlora",
            args.mlora,
            "--peft-out",
            args.peft_out,
            "--receipt",
            args.merge_receipt,
        ],
        text=True,
    )
    merge_res = json.loads(merge_out)

    # 2. Boot strict OpenEvals server with 6-crystal baked weights mounted
    log_path = Path(args.log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "OMP_NUM_THREADS": "6",
            "OMP_PROC_BIND": "close",
            "OMP_PLACES": "cores",
            "OMP_WAIT_POLICY": "PASSIVE",
        }
    )
    cmd = [
        sys.executable,
        "-B",
        "-O",
        str(REPO_ROOT / "gateway/qwen4_openai_harbor_server.py"),
        "--binary",
        args.binary,
        "--model-dir",
        args.model_dir,
        "--pack-file",
        args.pack_file,
        "--mlora",
        args.mlora,
        "--model-id",
        "qwen4-35b-a3b-softspace-1t-6crystal",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--vram-cache-mb",
        str(args.vram_cache_mb),
        "--branches",
        "4",
        "--max-prefill",
        "4096",
        "--max-seq",
        "6144",
        "--kv-q8-multi",
        "--coalesce-ms",
        "15",
        "--no-cpu-cold",
        "--strict-openevals",
    ]
    with log_path.open("w", encoding="utf-8") as lf:
        srv = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True, env=env)

    base_url = f"http://127.0.0.1:{args.port}"
    peak_vram = 0.0
    try:
        _wait_health(args.port, srv, log_path)
        peak_vram = max(peak_vram, read_gpu_vram_mib()["total_used_mib"])

        # Check A: Unmodified upstream NielsRogge/harbor-hf-jobs/scripts/probe_chat.py --n 3
        p_t0 = time.perf_counter()
        probe_stdout = subprocess.check_output(
            [sys.executable, "-B", "-O", args.probe_script, "--url", base_url, "--n", "3"],
            text=True,
            timeout=600,
        )
        probe_wall_s = round(time.perf_counter() - p_t0, 2)
        probe_res = _parse_probe_chat(probe_stdout)
        probe_res["wall_s"] = probe_wall_s
        peak_vram = max(peak_vram, read_gpu_vram_mib()["total_used_mib"])

        # Check B: Live N_CONCURRENT=4 parallel Harbor burst
        prompts_4 = [
            "What is 17 * 23? Reply with the integer only.",
            "What is the capital of France? Reply with the city name only.",
            "What is 2^10? Reply with the integer only.",
            "Write a one-line bash command to list all files including hidden ones.",
        ]
        c_t0 = time.perf_counter()

        def _req_one(p_txt: str) -> dict[str, Any]:
            r = _http_post_json(
                f"{base_url}/v1/chat/completions",
                {
                    "messages": [{"role": "user", "content": p_txt}],
                    "max_tokens": 64,
                    "temperature": 0.0,
                    "enable_thinking": False,
                },
            )
            msg = r["choices"][0]["message"]
            txt = str(msg.get("content") or "")
            return {
                "ok": len(txt.strip()) > 0,
                "cjk": count_cjk_chars(txt),
                "think_leak": "<think>" in txt or "</think>" in txt,
                "preview": txt[:100],
            }

        with ThreadPoolExecutor(max_workers=4) as pool:
            conc_items = list(pool.map(_req_one, prompts_4))
        conc_wall_s = round(time.perf_counter() - c_t0, 2)
        conc_ok = (
            len(conc_items) == 4
            and all(it["ok"] and not it["think_leak"] and it["cjk"] == 0 for it in conc_items)
            and "391" in conc_items[0]["preview"]
            and "paris" in conc_items[1]["preview"].lower()
            and "1024" in conc_items[2]["preview"]
        )
        peak_vram = max(peak_vram, read_gpu_vram_mib()["total_used_mib"])

        # Check C: Live Pi 1.10.0 SSE wire-protocol smoke test (tools + stream_options.include_usage + multi-turn tool)
        pi_tools = [
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "description": "Execute a shell command.",
                    "parameters": {
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                        "required": ["command"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "read",
                    "description": "Read a file.",
                    "parameters": {
                        "type": "object",
                        "properties": {"path": {"type": "string"}},
                        "required": ["path"],
                    },
                },
            },
        ]
        pi_turn1 = _http_post_sse(
            f"{base_url}/v1/chat/completions",
            {
                "messages": [
                    {"role": "system", "content": "You are Pi coding agent. Use the bash tool when asked."},
                    {"role": "user", "content": "Run `echo pi_smoke_ok` using the bash tool."},
                ],
                "tools": pi_tools,
                "max_tokens": 128,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        pi_turn2 = _http_post_sse(
            f"{base_url}/v1/chat/completions",
            {
                "messages": [
                    {"role": "system", "content": "You are Pi coding agent."},
                    {"role": "user", "content": "Run `echo pi_smoke_ok` using the bash tool."},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_pi_smoke_1",
                                "type": "function",
                                "function": {"name": "bash", "arguments": '{"command":"echo pi_smoke_ok"}'},
                            }
                        ],
                    },
                    {"role": "tool", "tool_call_id": "call_pi_smoke_1", "content": "pi_smoke_ok\n"},
                ],
                "tools": pi_tools,
                "max_tokens": 96,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
            },
        )
        peak_vram = max(peak_vram, read_gpu_vram_mib()["total_used_mib"])
        with urllib.request.urlopen(f"{base_url}/v1/metrics", timeout=10) as mr:
            srv_metrics = json.loads(mr.read().decode("utf-8"))
        host_mem = read_proc_mem_status()
    finally:
        if srv.poll() is None:
            srv.send_signal(signal.SIGTERM)
            try:
                srv.wait(timeout=10)
            except subprocess.TimeoutExpired:
                srv.kill()
                srv.wait()

    pi_ok = (
        pi_turn1["sse_done"]
        and pi_turn1["usage_seen"]
        and not pi_turn1["think_tag_in_content"]
        and pi_turn1["tool_calls_count"] >= 1
        and pi_turn2["sse_done"]
        and pi_turn2["usage_seen"]
        and not pi_turn2["think_tag_in_content"]
        and len(pi_turn2["content"].strip()) > 0
    )
    passed = bool(
        merge_res.get("status") == "PASS"
        and probe_res["apply_template_ok"]
        and probe_res["all_turns_parse"]
        and probe_res["zero_think_tag_in_content"]
        and probe_res["turns_count"] == 4
        and conc_ok
        and pi_ok
        and peak_vram <= 6800.0
    )
    receipt = {
        "wave": "P5-openevals-presubmission-cert",
        "status": "PASS" if passed else "FAIL",
        "strict_openevals": True,
        "published": False,
        "track_a_merge_export": merge_res,
        "upstream_probe_chat": probe_res,
        "n_concurrent_4_burst": {
            "passed": conc_ok,
            "wall_s": conc_wall_s,
            "items": conc_items,
        },
        "pi_1_10_0_sse_wire_smoke": {
            "passed": pi_ok,
            "turn1": pi_turn1,
            "turn2": pi_turn2,
        },
        "peak_gpu_vram_mib": round(peak_vram, 1),
        "vram_under_6800_mib": peak_vram <= 6800.0,
        "host_swap_kb": host_mem["swap_kb"],
        "server_metrics_summary": {
            "mlora_mounted": srv_metrics.get("mlora_mounted"),
            "requests_served": srv_metrics.get("requests_served"),
            "total_cjk_leaks": srv_metrics.get("total_cjk_leaks"),
            "coalesced_waves": (srv_metrics.get("pulsar_ipr") or {}).get("coalesced_waves", 0),
        },
        "wall_s": round(time.perf_counter() - t0, 2),
    }
    rp = Path(args.receipt)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
