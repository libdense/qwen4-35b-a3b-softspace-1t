#!/usr/bin/env python3
"""
download_weights.py - Hardware profiler and direct HuggingFace downloader for
upstream Qwen/Qwen4-35B-A3B base weights used with qwen4-35b-a3b-softspace-1t.

Zero external dependencies required for hardware profiling or --dry-run.
Requires `huggingface_hub` (`hf` / `huggingface-cli`) for actual weight download.
Zero assert statements (safe under `python3 -B -O`).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

DEFAULT_HF_REPO = "Qwen/Qwen4-35B-A3B"


def detect_gpu() -> dict:
    info = {"gpu_name": "none", "vram_mib": 0, "nvcc": bool(shutil.which("nvcc"))}
    if shutil.which("nvidia-smi"):
        p = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
        )
        if p.returncode == 0 and p.stdout.strip():
            parts = [x.strip() for x in p.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 2:
                info["gpu_name"] = parts[0]
                try:
                    info["vram_mib"] = int(float(parts[1]))
                except ValueError:
                    info["vram_mib"] = 0
    return info


def main() -> int:
    ap = argparse.ArgumentParser(description="Download upstream Qwen4-35B-A3B weights from HuggingFace.")
    ap.add_argument("--hf-repo", default=DEFAULT_HF_REPO, help=f"Upstream HF model repo (default: {DEFAULT_HF_REPO})")
    ap.add_argument("--models-dir", default="./models", help="Base directory for local model storage")
    ap.add_argument("--dry-run", action="store_true", help="Print hardware profile and download command without fetching")
    args = ap.parse_args()

    target_dir = Path(args.models_dir).expanduser().resolve() / "qwen4-35b-a3b"
    hw = detect_gpu()
    cli = shutil.which("hf") or shutil.which("huggingface-cli")
    if cli and Path(cli).name == "hf":
        cmd = [cli, "download", args.hf_repo, "--local-dir", str(target_dir)]
    else:
        cmd = [cli or "huggingface-cli", "download", args.hf_repo, "--local-dir", str(target_dir)]

    summary = {
        "upstream_repo": args.hf_repo,
        "target_dir": str(target_dir),
        "hardware": hw,
        "download_cmd": cmd,
        "launch_cmd_b1": f"SOFTSPACE_QWEN4_DIR={target_dir} ./bin/qwen4_swarm_cuda --serve --expert-q4 --cpu-cold --kv-d4 --spec-draft 4 --branches 1",
        "launch_cmd_b4": f"SOFTSPACE_QWEN4_DIR={target_dir} ./bin/qwen4_swarm_cuda --serve --expert-q4 --cpu-cold --kv-d4 --branches 4",
        "launch_cmd_low_ram": f"SOFTSPACE_QWEN4_DIR={target_dir} ./bin/qwen4_swarm_cuda --serve --expert-q4 --nvme-stream --cpu-cold --kv-d4 --spec-draft 4 --branches 1",
    }
    print(json.dumps(summary, indent=2))

    if args.dry_run:
        return 0

    if not cli:
        print("Error: install huggingface_hub first (`pip install -U huggingface_hub`).", file=sys.stderr)
        return 1

    target_dir.mkdir(parents=True, exist_ok=True)
    return subprocess.run(cmd).returncode


if __name__ == "__main__":
    raise SystemExit(main())
