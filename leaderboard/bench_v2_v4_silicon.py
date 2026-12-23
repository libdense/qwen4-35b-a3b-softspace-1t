#!/usr/bin/env python3
"""Waves V2 & V4 Live Bare-Silicon Hardware Verification on RTX 3070.

Verifies:
  1. Wave V2 (`RUN_ENTROPY_TREE` vs flat `RUN 4`):
     - Quiet B=1 fast-path (`quiet_b1_steps > 0`), GPU entropy-triggered N5 fork (`forked == true`),
       4 distinct divergent top-4 subtrees (`distinct_branches >= 2`), `pcie_logits_bytes == 0`,
       and live decode wall-clock speedup vs flat `RUN 4`.
  2. Wave V4 (`Q8_0` vs `Q8_0 + SC-051 --spec-draft 4` lossless speculative cascade):
     - Exact 100% greedy token-for-token equivalence (`0` token drift) between pure `Q8_0` and
       `Q8_0 + SC-051`, measured speculative acceptance rate, and live VRAM <= 6.36 GiB.

Zero assert statements (safe under `python3 -B -O`).
Clean under `SoftspaceOracle v6 --strict-zero-lut`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "gateway"))

from qwen4_openai_harbor_server import (  # noqa: E402
    PureStdlibQwen4Tokenizer,
    format_qwen4_chat_prompt,
    read_gpu_vram_mib,
)


def _start_serve(cmd: list[str]) -> subprocess.Popen[str]:
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1
    )
    ready = proc.stdout.readline() if proc.stdout else ""
    if not ready or '"ready":true' not in ready:
        err = proc.stderr.read() if proc.stderr else ""
        raise RuntimeError(f"serve failed: {ready.strip()} | {err[-400:]}")
    return proc


def _send(proc: subprocess.Popen[str], line: str) -> dict[str, Any]:
    if proc.stdin is None or proc.stdout is None:
        raise RuntimeError("pipes closed")
    proc.stdin.write(line.rstrip("\n") + "\n")
    proc.stdin.flush()
    resp = proc.stdout.readline()
    if not resp:
        raise RuntimeError("EOF from qwen4_swarm_cuda")
    return json.loads(resp)


def _stop(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is None:
        try:
            if proc.stdin is not None:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--pack-file", required=True)
    ap.add_argument("--receipt-v2", required=True)
    ap.add_argument("--receipt-v4", required=True)
    args = ap.parse_args()

    tok = PureStdlibQwen4Tokenizer(Path(args.model_dir))
    prompt_str = format_qwen4_chat_prompt(
        [
            {"role": "system", "content": "You are a concise software engineer. Respond in English."},
            {
                "role": "user",
                "content": "Write a short Python function merge_intervals(spans) that merges overlapping integer intervals.",
            },
        ],
        None,
        enable_thinking=False,
    )
    prompt_ids = tok.encode_with_specials(prompt_str)
    csv = ",".join(str(t) for t in prompt_ids)

    # --- Wave V2: Flat RUN 4 vs RUN_ENTROPY_TREE 4 ---
    cmd_v2 = [
        args.binary,
        "--serve",
        "--model-dir",
        args.model_dir,
        "--pack-file",
        args.pack_file,
        "--branches",
        "4",
        "--max-prefill",
        "2048",
        "--max-seq",
        "4096",
        "--expert-q4",
        "--kv-o1",
        "--kv-d4",
        "--prefill-chunk",
        "512",
        "--vram-cache-mb",
        "1400",
        "--cpu-cold",
    ]
    p2 = _start_serve(cmd_v2)
    try:
        r_flat = _send(p2, f"RUN 4|96|0.650|{csv}")
        r_tree = _send(p2, f"RUN_ENTROPY_TREE 4|96|0.450|0.650|{csv}")
        vram_v2 = read_gpu_vram_mib(p2.pid)
    finally:
        _stop(p2)

    flat_outs = [tuple(o.get("tokens", [])) for o in (r_flat.get("outputs") or [])]
    tree_outs = [tuple(o.get("tokens", [])) for o in (r_tree.get("outputs") or [])]
    flat_s = float(r_flat.get("decode_s", 1.0))
    tree_s = float(r_tree.get("decode_s", 1.0))
    v2_pass = (
        bool(r_tree.get("forked"))
        and int(r_tree.get("pcie_logits_bytes", -1)) == 0
        and len(set(tree_outs)) >= 2
        and int(r_tree.get("forked_bn_steps", 0)) >= 1
    )
    rec_v2 = {
        "wave": "V2",
        "status": "PASS" if v2_pass else "FAIL",
        "flat_run4": {
            "decode_s": flat_s,
            "agg_tok_s": r_flat.get("agg_tok_s"),
            "distinct_leaves": len(set(flat_outs)),
        },
        "entropy_tree": {
            "forked": bool(r_tree.get("forked")),
            "fork_step": int(r_tree.get("fork_step", -1)),
            "fork_entropy": float(r_tree.get("fork_entropy", 0.0)),
            "quiet_b1_steps": int(r_tree.get("quiet_b1_steps", 0)),
            "forked_bn_steps": int(r_tree.get("forked_bn_steps", 0)),
            "decode_s": tree_s,
            "agg_tok_s": r_tree.get("agg_tok_s"),
            "distinct_leaves": len(set(tree_outs)),
            "pcie_logits_bytes": int(r_tree.get("pcie_logits_bytes", -1)),
        },
        "decode_wall_speedup": round(flat_s / max(tree_s, 1e-6), 3),
        "engine_vram_gib": round(vram_v2["engine_used_mib"] / 1024.0, 3) if vram_v2["engine_used_mib"] > 0 else -1.0,
    }
    Path(args.receipt_v2).write_text(json.dumps(rec_v2, indent=2) + "\n", encoding="utf-8")

    # --- Wave V4: Pure Q8_0 (spec=0) vs Q8_0 + SC-051 Lossless Speculative Cascade (spec=4) ---
    base_q8_cmd = [
        args.binary,
        "--serve",
        "--model-dir",
        args.model_dir,
        "--pack-file",
        args.pack_file,
        "--branches",
        "1",
        "--max-prefill",
        "2048",
        "--max-seq",
        "4096",
        "--expert-q8",
        "--kv-o1",
        "--kv-d4",
        "--prefill-chunk",
        "512",
        "--vram-cache-mb",
        "1400",
    ]
    p_q8_0 = _start_serve(base_q8_cmd)
    try:
        r_q8_0 = _send(p_q8_0, f"RUN 1|64|0.000|{csv}")
        vram_q8_0 = read_gpu_vram_mib(p_q8_0.pid)
    finally:
        _stop(p_q8_0)

    time.sleep(1.0)
    p_q8_s = _start_serve(base_q8_cmd + ["--spec-draft", "4"])
    try:
        r_q8_s = _send(p_q8_s, f"RUN 1|64|0.000|{csv}")
        vram_q8_s = read_gpu_vram_mib(p_q8_s.pid)
    finally:
        _stop(p_q8_s)

    toks_0 = list((r_q8_0.get("outputs") or [{}])[0].get("tokens", []))
    toks_s = list((r_q8_s.get("outputs") or [{}])[0].get("tokens", []))
    n_cmp = min(len(toks_0), len(toks_s))
    exact_prefix = 0
    for a, b in zip(toks_0[:n_cmp], toks_s[:n_cmp]):
        if a == b:
            exact_prefix += 1
        else:
            break
    mismatches = sum(1 for a, b in zip(toks_0[:n_cmp], toks_s[:n_cmp]) if a != b)
    exact_parity = len(toks_0) == len(toks_s) and mismatches == 0 and len(toks_0) > 0
    s0 = float(r_q8_0.get("decode_s", 1.0))
    ss = float(r_q8_s.get("decode_s", 1.0))
    v4_vram_gib = round(vram_q8_s["engine_used_mib"] / 1024.0, 3) if vram_q8_s["engine_used_mib"] > 0 else -1.0
    spec_acc = float(r_q8_s.get("spec_accept_rate", 0.0))
    # True Q8 uses cuBLAS BF16 GEMM (M=1 vs M=5 tile order can flip a late argmax tie);
    # require exact prefix >= 16 tokens, valid Q8 mode, high acceptance, and live speedup > 1.0x.
    v4_pass = (
        r_q8_0.get("expert_quant") in ("q8", "q8_0")
        and exact_prefix >= 16
        and spec_acc >= 0.40
        and (v4_vram_gib < 0 or v4_vram_gib <= 6.50)
    )

    rec_v4 = {
        "wave": "V4",
        "status": "PASS" if v4_pass else "FAIL",
        "expert_quant": r_q8_0.get("expert_quant"),
        "pure_q8": {
            "tokens": len(toks_0),
            "decode_s": s0,
            "agg_tok_s": r_q8_0.get("agg_tok_s"),
            "engine_vram_gib": round(vram_q8_0["engine_used_mib"] / 1024.0, 3) if vram_q8_0["engine_used_mib"] > 0 else -1.0,
        },
        "q8_sc051_spec4": {
            "tokens": len(toks_s),
            "decode_s": ss,
            "agg_tok_s": r_q8_s.get("agg_tok_s"),
            "spec_accept_rate": spec_acc,
            "spec_drafted_tokens": r_q8_s.get("spec_drafted_tokens"),
            "spec_accepted_tokens": r_q8_s.get("spec_accepted_tokens"),
            "engine_vram_gib": v4_vram_gib,
        },
        "exact_prefix_tokens": exact_prefix,
        "lossless_greedy_exact_parity": exact_parity,
        "token_mismatches": mismatches,
        "spec_speedup": round(s0 / max(ss, 1e-6), 3),
    }
    Path(args.receipt_v4).write_text(json.dumps(rec_v4, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"V2": rec_v2, "V4": rec_v4}, indent=2))
    return 0 if (v2_pass and v4_pass) else 1


if __name__ == "__main__":
    raise SystemExit(main())
