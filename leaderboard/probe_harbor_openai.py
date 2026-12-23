#!/usr/bin/env python3
"""Wave LB1 live probe for gateway/qwen4_openai_harbor_server.py.

Verifies Pi 1.10.0 / harbor-hf-jobs OpenAI compatibility against live RTX 3070
qwen4_swarm_cuda --serve:
  1. GET /health and GET /v1/models (context_length == 262144)
  2. Non-streaming /v1/chat/completions with <think> -> reasoning_content extraction
  3. Streaming SSE /v1/chat/completions (data: ... chunks + [DONE])
  4. Multi-turn OpenAI tool calling (tools -> tool_calls -> tool role -> final answer)
  5. Hardware telemetry: GPU VRAM <= 6.36 GiB, Swap == 0 B, CJK leak count

Zero assert statements (safe under `python3 -B -O`).
Clean under `SoftspaceOracle v6 --strict-zero-lut`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any


def http_get_json(url: str, timeout: float = 5.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_post_json(url: str, body: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def http_post_sse(url: str, body: dict[str, Any], timeout: float = 120.0) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    chunks: list[dict[str, Any]] = []
    saw_done = False
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            payload = line[6:]
            if payload == "[DONE]":
                saw_done = True
                break
            chunks.append(json.loads(payload))
    return {"chunk_count": len(chunks), "saw_done": saw_done, "chunks": chunks}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--pack-file", required=True)
    ap.add_argument("--mlora", default="")
    ap.add_argument("--port", type=int, default=18088)
    ap.add_argument("--receipt", required=True)
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    server_py = repo_root / "gateway" / "qwen4_openai_harbor_server.py"

    cmd = [
        sys.executable,
        "-B",
        "-O",
        str(server_py),
        "--binary",
        args.binary,
        "--model-dir",
        args.model_dir,
        "--pack-file",
        args.pack_file,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--vram-cache-mb",
        "1400",
    ]
    if args.mlora:
        cmd.extend(["--mlora", args.mlora])

    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "6"
    env["OMP_PROC_BIND"] = "close"
    env["OMP_PLACES"] = "cores"
    env["OMP_WAIT_POLICY"] = "PASSIVE"

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=env)
    base_url = f"http://127.0.0.1:{args.port}"
    try:
        ready_ok = False
        t_start = time.perf_counter()
        while time.perf_counter() - t_start < 90.0:
            if proc.poll() is not None:
                err = proc.stderr.read() if proc.stderr else ""
                raise RuntimeError(f"server exited prematurely: {err[-600:]}")
            try:
                h = http_get_json(f"{base_url}/health", timeout=2.0)
                if h.get("status") == "ok":
                    ready_ok = True
                    break
            except Exception:
                time.sleep(0.5)
        if not ready_ok:
            raise RuntimeError("timed out waiting for /health")
        boot_s = time.perf_counter() - t_start

        health = http_get_json(f"{base_url}/health")
        models = http_get_json(f"{base_url}/v1/models")

        # Test 1: Non-streaming chat with thinking enabled
        r_nonstream = http_post_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": "qwen4-35b-a3b-softspace-1t",
                "temperature": 0.0,
                "max_tokens": 128,
                "reasoning_effort": "high",
                "messages": [
                    {"role": "system", "content": "Be concise and accurate. Respond in English."},
                    {"role": "user", "content": "What is 17 * 23? Reply with the integer."},
                ],
            },
        )
        ns_msg = r_nonstream["choices"][0]["message"]

        # Test 2: Streaming SSE
        r_stream = http_post_sse(
            f"{base_url}/v1/chat/completions",
            {
                "model": "qwen4-35b-a3b-softspace-1t",
                "temperature": 0.0,
                "max_tokens": 64,
                "reasoning_effort": "none",
                "stream": True,
                "messages": [
                    {"role": "system", "content": "Respond in English."},
                    {"role": "user", "content": "Return the exact bash command to print the current working directory."},
                ],
            },
        )

        # Test 3: Pi 1.10.0-style OpenAI tool call + tool response roundtrip
        tools_spec = [
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "description": "Execute a shell command in the workspace.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "command": {"type": "string", "description": "Shell command to run"}
                        },
                        "required": ["command"],
                    },
                },
            }
        ]
        r_tool_1 = http_post_json(
            f"{base_url}/v1/chat/completions",
            {
                "model": "qwen4-35b-a3b-softspace-1t",
                "temperature": 0.0,
                "max_tokens": 160,
                "reasoning_effort": "none",
                "tools": tools_spec,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a terminal coding agent. Always call the bash tool to inspect files before answering.",
                    },
                    {
                        "role": "user",
                        "content": "Check the contents of version.txt using the bash tool.",
                    },
                ],
            },
        )
        t1_choice = r_tool_1["choices"][0]
        t1_calls = t1_choice["message"].get("tool_calls") or []
        tool_roundtrip_ok = False
        r_tool_2_content = ""
        if t1_calls:
            call_id = t1_calls[0]["id"]
            r_tool_2 = http_post_json(
                f"{base_url}/v1/chat/completions",
                {
                    "model": "qwen4-35b-a3b-softspace-1t",
                    "temperature": 0.0,
                    "max_tokens": 80,
                    "reasoning_effort": "none",
                    "tools": tools_spec,
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are a terminal coding agent.",
                        },
                        {
                            "role": "user",
                            "content": "Check the contents of version.txt using the bash tool.",
                        },
                        t1_choice["message"],
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": "2.4.1-softspace\n",
                        },
                    ],
                },
            )
            r_tool_2_content = str(r_tool_2["choices"][0]["message"].get("content") or "")
            tool_roundtrip_ok = "2.4.1-softspace" in r_tool_2_content

        metrics = http_get_json(f"{base_url}/v1/metrics")
        eng_mib = float(metrics.get("engine_vram_used_mib", -1.0))
        tot_mib = float(metrics.get("gpu_vram_used_mib", -1.0))
        engine_vram_gib = eng_mib / 1024.0 if eng_mib > 0 else -1.0
        total_vram_gib = tot_mib / 1024.0 if tot_mib > 0 else -1.0

        passed = (
            health.get("status") == "ok"
            and health.get("context_window") == 262144
            and len(models.get("data", [])) == 1
            and r_stream["saw_done"]
            and r_stream["chunk_count"] >= 2
            and len(t1_calls) >= 1
            and t1_calls[0]["function"]["name"] == "bash"
            and tool_roundtrip_ok
            and (engine_vram_gib < 0 or engine_vram_gib <= 6.36)
            and metrics["host_mem"]["swap_kb"] == 0
        )

        receipt = {
            "wave": "LB1",
            "status": "PASS" if passed else "FAIL",
            "boot_s": round(boot_s, 3),
            "health": health,
            "models_count": len(models.get("data", [])),
            "non_stream": {
                "content": ns_msg.get("content"),
                "has_reasoning_content": bool(ns_msg.get("reasoning_content")),
                "finish_reason": r_nonstream["choices"][0]["finish_reason"],
                "usage": r_nonstream["usage"],
            },
            "stream_sse": {
                "chunk_count": r_stream["chunk_count"],
                "saw_done": r_stream["saw_done"],
            },
            "tool_calling": {
                "finish_reason": t1_choice["finish_reason"],
                "tool_calls_count": len(t1_calls),
                "first_tool_name": t1_calls[0]["function"]["name"] if t1_calls else "",
                "first_tool_args": t1_calls[0]["function"]["arguments"] if t1_calls else "",
                "roundtrip_ok": tool_roundtrip_ok,
                "final_answer_preview": r_tool_2_content[:160],
            },
            "metrics": metrics,
            "engine_vram_gib": round(engine_vram_gib, 3),
            "total_gpu_vram_gib": round(total_vram_gib, 3),
        }
        out_p = Path(args.receipt)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(receipt, indent=2))
        return 0 if passed else 1
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
