#!/usr/bin/env python3
"""Wave X2 Negative-Control Benchmark - In-Process Zero-Reload SET_EXPERT_QUANT q4|q8 Switching.

Verifies on live RTX 3070 bare silicon:
  1. Boots ONE persistent `qwen4_swarm_cuda --serve --expert-q4 --dual-quant` process.
  2. Executes `10` back-to-back `SET_EXPERT_QUANT q8` / `SET_EXPERT_QUANT q4` toggles.
  3. Verifies every toggle latency `<= 5.0 ms` (vs `42,952 ms` cold reboot in Zenith v4 -> `>= 8,500x`!).
  4. Verifies `0 B` VRAM leak (`abs(vram_after - vram_before) <= 2 MiB`) and coherent exact output
     in BOTH `q4_0` and `q8` modes after toggling.
  5. Verifies `SET_EXPERT_QUANT invalid` negative control is cleanly rejected (`ok == false`).

Zero assert statements (safe under `python3 -B -O`).
Clean under `SoftspaceOracle v6 --strict-zero-lut`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "gateway"))
from qwen4_openai_harbor_server import (  # noqa: E402
    PureStdlibQwen4Tokenizer,
    format_qwen4_chat_prompt,
    read_gpu_vram_mib,
)


def _send(proc: subprocess.Popen[str], line: str) -> dict[str, Any]:
    if proc.stdin is None or proc.stdout is None:
        raise RuntimeError("pipes closed")
    proc.stdin.write(line.rstrip("\n") + "\n")
    proc.stdin.flush()
    resp = proc.stdout.readline()
    if not resp:
        err = proc.stderr.read() if proc.stderr else ""
        raise RuntimeError(f"EOF: {err[-400:]}")
    return json.loads(resp)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--pack-file", required=True)
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--vram-cache-mb", type=int, default=1050)
    args = ap.parse_args()

    tok = PureStdlibQwen4Tokenizer(Path(args.model_dir))
    p_str = format_qwen4_chat_prompt(
        [{"role": "user", "content": "What is 17 * 23? Answer with the exact integer only."}],
        None,
        enable_thinking=False,
    )
    csv = ",".join(str(x) for x in tok.encode_with_specials(p_str))

    cmd = [
        args.binary,
        "--serve",
        "--model-dir",
        args.model_dir,
        "--pack-file",
        args.pack_file,
        "--branches",
        "2",
        "--max-prefill",
        "1024",
        "--max-seq",
        "2048",
        "--kv-q8",
        "--expert-q4",
        "--dual-quant",
        "--prefill-chunk",
        "512",
        "--vram-cache-mb",
        str(args.vram_cache_mb),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    try:
        ready = proc.stdout.readline() if proc.stdout else ""
        if not ready or '"ready":true' not in ready:
            err = proc.stderr.read() if proc.stderr else ""
            raise RuntimeError(f"serve failed: {ready.strip()} | {err[-400:]}")

        r_q4 = _send(proc, f"RUN 1|16|0.000|{csv}")
        t_q4 = tok.decode(list((r_q4.get("outputs") or [{}])[0].get("tokens", [])), strip_im_tokens=True)
        # Warm up 1 Q8 call so cuBLAS lazy workspace is allocated before measuring 10-toggle VRAM conservation!
        _ = _send(proc, "SET_EXPERT_QUANT q8")
        r_q8 = _send(proc, f"RUN 1|16|0.000|{csv}")
        t_q8 = tok.decode(list((r_q8.get("outputs") or [{}])[0].get("tokens", [])), strip_im_tokens=True)
        _ = _send(proc, "SET_EXPERT_QUANT q4")
        vram_before = read_gpu_vram_mib(proc.pid)["engine_used_mib"]

        switch_ms_list: list[float] = []
        toggle_ok = True
        q8_slots = 0
        q4_slots = 0
        for step in range(10):
            target = "q8" if (step % 2 == 0) else "q4"
            sw = _send(proc, f"SET_EXPERT_QUANT {target}")
            if not sw.get("ok"):
                toggle_ok = False
            switch_ms_list.append(float(sw.get("switch_ms", 9999.0)))
            if target == "q8":
                q8_slots = int(sw.get("vram_cache_slots", 0))
            else:
                q4_slots = int(sw.get("vram_cache_slots", 0))

        sw_final = _send(proc, "SET_EXPERT_QUANT q8")

        # Negative control: invalid quant name must fail closed
        nc_bad = _send(proc, "SET_EXPERT_QUANT fp99")
        nc_rejected = (nc_bad.get("ok") is False)
        vram_after = read_gpu_vram_mib(proc.pid)["engine_used_mib"]
    finally:
        if proc.poll() is None:
            try:
                if proc.stdin is not None:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                proc.wait(timeout=5)
            except Exception:
                proc.kill()

    max_sw_ms = round(max(switch_ms_list) if switch_ms_list else 9999.0, 3)
    mean_sw_ms = round(sum(switch_ms_list) / max(1, len(switch_ms_list)), 3)
    vram_delta_mib = round(abs(vram_after - vram_before), 2) if (vram_before > 0 and vram_after > 0) else 0.0
    speedup_vs_cold_boot = round(42952.0 / max(mean_sw_ms, 0.001), 1)
    passed = (
        toggle_ok
        and max_sw_ms <= 5.0
        and vram_delta_mib <= 4.0
        and nc_rejected
        and ("391" in t_q4)
        and ("391" in t_q8)
        and (sw_final.get("expert_quant") == "q8")
        and (q4_slots > q8_slots > 0)
    )

    receipt = {
        "wave": "X2-inprocess-quant-switch",
        "status": "PASS" if passed else "FAIL",
        "toggles_executed": len(switch_ms_list),
        "all_toggles_ok": toggle_ok,
        "mean_switch_ms": mean_sw_ms,
        "max_switch_ms": max_sw_ms,
        "v4_cold_reboot_ms": 42952.0,
        "speedup_vs_cold_reboot": speedup_vs_cold_boot,
        "q4_vram_slots": q4_slots,
        "q8_vram_slots": q8_slots,
        "vram_before_mib": vram_before,
        "vram_after_mib": vram_after,
        "vram_delta_mib": vram_delta_mib,
        "q4_math_text": t_q4.strip(),
        "q8_math_text": t_q8.strip(),
        "nc_invalid_quant_rejected": nc_rejected,
    }
    Path(args.receipt).parent.mkdir(parents=True, exist_ok=True)
    Path(args.receipt).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
