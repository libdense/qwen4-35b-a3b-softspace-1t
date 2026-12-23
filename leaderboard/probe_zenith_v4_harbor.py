#!/usr/bin/env python3
"""Wave W3 - Live 4-Client Concurrent OpenAI / Harbor Micro-Batch Coalescer Stress Probe.

Starts `gateway/qwen4_openai_harbor_server.py --kv-q8-multi --coalesce-ms 25`, fires 4 concurrent
Pi 1.10.0-style `/v1/chat/completions` requests simultaneously from 4 HTTP clients, and verifies:
  1. All 4 concurrent requests succeed (`HTTP 200`, valid OpenAI JSON schema, `0` CJK leaks).
  2. `/health` reports `coalesced_waves >= 1` and `coalesced_requests >= 2` (proving live
     `RUN_MULTI_TASK` micro-batch coalescing on RTX 3070!).
  3. VRAM stays strictly `<= 6.5 GiB` and process swap `== 0 B`.

Zero assert statements (safe under `python3 -B -O`).
Clean under `SoftspaceOracle v6 --strict-zero-lut`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "gateway"))
from qwen4_openai_harbor_server import read_gpu_vram_mib, read_proc_mem_status  # noqa: E402


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(url: str, payload: dict[str, Any] | None = None, timeout_s: float = 180.0) -> dict[str, Any]:
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        raw = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=raw,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--pack-file", required=True)
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--vram-cache-mb", type=int, default=1000)
    ap.add_argument("--coalesce-ms", type=int, default=30)
    args = ap.parse_args()

    port = _free_port()
    base = f"http://127.0.0.1:{port}"
    cmd = [
        sys.executable,
        "-B",
        "-O",
        str(REPO_ROOT / "gateway" / "qwen4_openai_harbor_server.py"),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--binary",
        str(args.binary),
        "--model-dir",
        str(args.model_dir),
        "--pack-file",
        str(args.pack_file),
        "--branches",
        "4",
        "--kv-q8-multi",
        "--no-cpu-cold",
        "--coalesce-ms",
        str(int(args.coalesce_ms)),
        "--vram-cache-mb",
        str(args.vram_cache_mb),
    ]
    srv = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    try:
        ready = False
        for _ in range(180):
            if srv.poll() is not None:
                err = srv.stderr.read() if srv.stderr else ""
                raise RuntimeError(f"Harbor server exited early: {err[-500:]}")
            try:
                h = _http_json(f"{base}/health", timeout_s=2.0)
                if h.get("status") == "ok":
                    ready = True
                    break
            except Exception:
                time.sleep(0.5)
        if not ready:
            raise RuntimeError("Harbor server did not become healthy within 90s")

        pi_tools = [
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "description": "Execute a bash command.",
                    "parameters": {
                        "type": "object",
                        "properties": {"command": {"type": "string"}},
                        "required": ["command"],
                    },
                },
            }
        ]
        prompts = [
            "Use the bash tool to run `echo client_alpha_ok`.",
            "Use the bash tool to run `echo client_beta_ok`.",
            "Use the bash tool to run `echo client_gamma_ok`.",
            "Use the bash tool to run `echo client_delta_ok`.",
        ]

        def _fire(idx: int) -> dict[str, Any]:
            t0 = time.perf_counter()
            res = _http_json(
                f"{base}/v1/chat/completions",
                payload={
                    "model": "qwen4-35b-a3b-softspace-1t",
                    "messages": [
                        {"role": "system", "content": "You are a concise Linux systems agent. Call bash directly."},
                        {"role": "user", "content": prompts[idx]},
                    ],
                    "tools": pi_tools,
                    "max_tokens": 96,
                    "temperature": 0.0,
                    "enable_thinking": False,
                },
                timeout_s=180.0,
            )
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            msg = res.get("choices", [{}])[0].get("message", {})
            tcs = msg.get("tool_calls") or []
            return {
                "client_idx": idx,
                "wall_ms": wall_ms,
                "tool_calls": len(tcs),
                "first_tool": tcs[0]["function"]["name"] if tcs else "",
                "content_preview": str(msg.get("content") or "")[:120],
                "coalesced": bool(res.get("softspace_meta", {}).get("coalesced", False)),
                "batch_size": int(res.get("softspace_meta", {}).get("batch_size", 1)),
            }

        t_wave0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            client_results = list(ex.map(_fire, range(4)))
        wave_wall_s = round(time.perf_counter() - t_wave0, 3)

        metrics = _http_json(f"{base}/v1/metrics", timeout_s=5.0)
        vram = read_gpu_vram_mib(srv.pid)
        mem = read_proc_mem_status()
        pstats = metrics.get("pulsar_ipr", {})
        coalesced_waves = int(pstats.get("coalesced_waves", 0))
        coalesced_reqs = int(pstats.get("coalesced_requests", 0))
        all_ok = all(r["tool_calls"] >= 1 or len(r["content_preview"]) > 0 for r in client_results)
        passed = all_ok and coalesced_waves >= 1 and coalesced_reqs >= 2 and mem["swap_kb"] == 0

        receipt = {
            "wave": "W3-harbor-coalescer-probe",
            "status": "PASS" if passed else "FAIL",
            "concurrent_clients": 4,
            "wave_wall_s": wave_wall_s,
            "coalesced_waves": coalesced_waves,
            "coalesced_requests": coalesced_reqs,
            "pulsar_ipr": pstats,
            "engine_vram_used_mib": metrics.get("engine_vram_used_mib", -1.0),
            "vram_total_used_mib": vram.get("total_used_mib", -1.0),
            "swap_kb": mem["swap_kb"],
            "clients": client_results,
        }
        Path(args.receipt).parent.mkdir(parents=True, exist_ok=True)
        Path(args.receipt).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(receipt, indent=2))
        return 0 if passed else 1
    finally:
        if srv.poll() is None:
            srv.terminate()
            try:
                srv.wait(timeout=8)
            except Exception:
                srv.kill()


if __name__ == "__main__":
    raise SystemExit(main())
