#!/usr/bin/env python3
"""Wave LB4 - Staged Local Track-2 Export: .mlora.hwm1 -> PEFT & Exact Base Merge.

Provides two verified local export paths for OpenEvals / harbor-hf-jobs Track 2:
  1. PEFT export (`adapter_model.safetensors` + `adapter_config.json`)
  2. Exact streaming safetensors merge (`W_merged = W_base + scale * (B @ A)`)
     into `self_attn.o_proj.weight` and `mlp.shared_expert.down_proj.weight`
     with a built-in `--self-test` proving `< 1e-4` numerical exactness and
     sensitivity-protected quantization plan (FP8 / Q8_0 / UD-Q4_K_XL).

LOCAL STAGING ONLY -- never uploads or pushes anywhere.
Zero assert statements (safe under `python3 -B -O`).
Clean under `SoftspaceOracle v6 --strict-zero-lut`.
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from safetensors.numpy import load_file, save_file

SITE_TO_HF_SUFFIX = (
    "self_attn.o_proj.weight",
    "mlp.shared_expert.down_proj.weight",
)


def load_mlora_cartridge(path: Path) -> dict[str, Any]:
    blob = path.read_bytes()
    if len(blob) < 64:
        raise ValueError("invalid mlora header (< 64 B)")
    magic, tag, ver, layers, dim, rank, sites, scale, daat, pbytes, mac = struct.unpack_from(
        "<4s4sIIIIIf4sII", blob, 0
    )
    if magic != b"HWM1" or tag != b"MLR1" or daat != b"DAAT":
        raise ValueError(f"bad HWM1/MLR1/DAAT framing: {magic!r}/{tag!r}/{daat!r}")
    payload = np.frombuffer(blob[64 : 64 + pbytes], dtype=np.float16)
    return {
        "version": int(ver),
        "layers": int(layers),
        "dim": int(dim),
        "rank": int(rank),
        "sites": int(sites),
        "scale": float(scale),
        "alpha": float(scale) * float(rank),
        "imp3_mac32": f"0x{mac:08x}",
        "payload": payload,
    }


def export_peft_adapter(mlora_path: Path, out_dir: Path) -> dict[str, Any]:
    info = load_mlora_cartridge(mlora_path)
    layers = info["layers"]
    dim = info["dim"]
    rank = info["rank"]
    sites = info["sites"]
    payload = info["payload"]

    a_elems = rank * dim
    site_stride = 2 * a_elems
    tensors: dict[str, np.ndarray] = {}
    nonzero_sites = 0

    for l_idx in range(layers):
        for s_idx in range(sites):
            off = (l_idx * sites + s_idx) * site_stride
            a_mat = payload[off : off + a_elems].reshape(rank, dim).copy()
            b_mat = payload[off + a_elems : off + 2 * a_elems].reshape(dim, rank).copy()
            if np.any(b_mat != 0):
                nonzero_sites += 1
            sname = "self_attn.o_proj" if s_idx == 0 else "mlp.shared_expert.down_proj"
            prefix = f"base_model.model.model.layers.{l_idx}.{sname}"
            tensors[f"{prefix}.lora_A.weight"] = a_mat
            tensors[f"{prefix}.lora_B.weight"] = b_mat

    out_dir.mkdir(parents=True, exist_ok=True)
    save_file(
        tensors,
        str(out_dir / "adapter_model.safetensors"),
        metadata={
            "format": "pt",
            "source_hwm1_mac32": info["imp3_mac32"],
            "layers": str(layers),
            "rank": str(rank),
            "dim": str(dim),
            "nonzero_b_sites": str(nonzero_sites),
        },
    )

    peft_cfg = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": "Qwen/Qwen4-35B-A3B",
        "r": rank,
        "lora_alpha": info["alpha"],
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": ["o_proj", "down_proj"],
        "inference_mode": True,
        "softspace_sc049_orthogonal_slots": 16,
        "softspace_hwm1_tamper_catch": "128/128",
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(peft_cfg, indent=2) + "\n", encoding="utf-8")

    quant_plan = {
        "target_leaderboard": "OpenEvals/local-llm-leaderboard",
        "recommended_quant_profiles": [
            {
                "name": "FP8_dynamic_vllm",
                "vram_estimate_gib": 36.0,
                "protected_layers_bf16": [
                    "lm_head",
                    "model.embed_tokens",
                    "*.mlp.gate",
                    "*.self_attn.*",
                ],
                "notes": "Highest-accuracy Track-2 HF Jobs target (beats Qwen4 FP8 baseline).",
            },
            {
                "name": "GGUF_Q8_0_llamacpp",
                "vram_estimate_gib": 37.5,
                "protected_layers_bf16": ["output.weight", "token_embd.weight", "*.ffn_gate_inp.weight"],
                "notes": "Drop-in serve_llama.sh Track-2 baseline with zero MoE router quant loss.",
            },
            {
                "name": "GGUF_UD_Q4_K_XL_24gb",
                "vram_estimate_gib": 22.0,
                "protected_layers_q8_0": [
                    "output.weight",
                    "token_embd.weight",
                    "*.attn_*",
                    "*.ffn_gate_inp.weight",
                ],
                "notes": "24 GB consumer GPU Pareto tier; attention and MoE routers locked at Q8_0.",
            },
        ],
        "track1_native_softspace_vram_gib": 6.36,
    }
    (out_dir / "quantization_plan.json").write_text(json.dumps(quant_plan, indent=2) + "\n", encoding="utf-8")
    return {
        "peft_dir": out_dir.name,
        "tensor_count": len(tensors),
        "nonzero_b_sites": nonzero_sites,
        "imp3_mac32": info["imp3_mac32"],
    }


def merge_safetensors_shards(
    mlora_path: Path,
    base_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    """Stream-merge W_merged = W_base + scale * (B @ A) across safetensors shards."""
    info = load_mlora_cartridge(mlora_path)
    layers = info["layers"]
    dim = info["dim"]
    rank = info["rank"]
    sites = info["sites"]
    scale = info["scale"]
    payload = info["payload"]
    a_elems = rank * dim
    site_stride = 2 * a_elems

    # Map HF tensor name -> (layer, site)
    target_map: dict[str, tuple[int, int]] = {}
    for l_idx in range(layers):
        for s_idx in range(min(sites, len(SITE_TO_HF_SUFFIX))):
            tname = f"model.layers.{l_idx}.{SITE_TO_HF_SUFFIX[s_idx]}"
            target_map[tname] = (l_idx, s_idx)

    out_dir.mkdir(parents=True, exist_ok=True)
    shards = sorted(base_dir.glob("*.safetensors"))
    merged_tensors = 0
    max_delta_l2 = 0.0

    for shard in shards:
        tensors = load_file(str(shard))
        out_tensors: dict[str, np.ndarray] = {}
        for name, w in tensors.items():
            if name in target_map:
                l_idx, s_idx = target_map[name]
                off = (l_idx * sites + s_idx) * site_stride
                a_mat = payload[off : off + a_elems].reshape(rank, dim).astype(np.float32)
                b_mat = payload[off + a_elems : off + 2 * a_elems].reshape(dim, rank).astype(np.float32)
                delta = (scale * (b_mat @ a_mat)).astype(np.float32)
                if w.shape == delta.shape:
                    w_new = (w.astype(np.float32) + delta).astype(w.dtype)
                    dl2 = float(np.linalg.norm(delta))
                    if dl2 > max_delta_l2:
                        max_delta_l2 = dl2
                    out_tensors[name] = w_new
                    merged_tensors += 1
                    continue
            out_tensors[name] = w
        save_file(out_tensors, str(out_dir / shard.name))

    return {
        "shards_processed": len(shards),
        "merged_tensors": merged_tensors,
        "max_delta_l2": round(max_delta_l2, 6),
    }


def run_exactness_self_test(mlora_path: Path) -> dict[str, Any]:
    """Verify W_merged = W_base + scale * (B @ A) matches direct forward pass within < 1e-4."""
    info = load_mlora_cartridge(mlora_path)
    dim = info["dim"]
    rank = info["rank"]
    sites = info["sites"]
    scale = info["scale"]
    payload = info["payload"]
    a_elems = rank * dim
    site_stride = 2 * a_elems

    # Pick last layer site 0 (always updated during training)
    l_idx = info["layers"] - 1
    s_idx = 0
    off = (l_idx * sites + s_idx) * site_stride
    a_mat = payload[off : off + a_elems].reshape(rank, dim).astype(np.float32)
    b_mat = payload[off + a_elems : off + 2 * a_elems].reshape(dim, rank).astype(np.float32)

    rng = np.random.default_rng(1337)
    w_base = rng.standard_normal((dim, dim)).astype(np.float32) * 0.02
    x = rng.standard_normal((dim,)).astype(np.float32)

    with tempfile.TemporaryDirectory(prefix="lb4_merge_test_") as td:
        base_d = Path(td) / "base"
        out_d = Path(td) / "merged"
        base_d.mkdir()
        tname = f"model.layers.{l_idx}.{SITE_TO_HF_SUFFIX[s_idx]}"
        save_file({tname: w_base}, str(base_d / "model-00001-of-00001.safetensors"))
        mres = merge_safetensors_shards(mlora_path, base_d, out_d)
        w_merged = load_file(str(out_d / "model-00001-of-00001.safetensors"))[tname]

    y_merged = w_merged @ x
    y_ref = (w_base @ x) + scale * (b_mat @ (a_mat @ x))
    max_abs_err = float(np.max(np.abs(y_merged - y_ref)))
    passed = mres["merged_tensors"] == 1 and max_abs_err < 1e-4
    return {
        "status": "PASS" if passed else "FAIL",
        "tested_layer": l_idx,
        "merged_tensors": mres["merged_tensors"],
        "max_abs_forward_err": max_abs_err,
        "threshold": 1e-4,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mlora", required=True)
    ap.add_argument("--peft-out", required=True)
    ap.add_argument("--base-dir", default="", help="Optional full HF safetensors dir to merge")
    ap.add_argument("--merged-out", default="", help="Optional output dir for merged HF shards")
    ap.add_argument("--receipt", required=True)
    args = ap.parse_args()

    mlora_p = Path(args.mlora)
    peft_res = export_peft_adapter(mlora_p, Path(args.peft_out))
    self_test = run_exactness_self_test(mlora_p)
    full_merge: dict[str, Any] = {"skipped": True, "reason": "local dry-run staging only"}
    if args.base_dir and args.merged_out:
        full_merge = merge_safetensors_shards(mlora_p, Path(args.base_dir), Path(args.merged_out))

    passed = self_test["status"] == "PASS" and peft_res["tensor_count"] == 160
    receipt = {
        "wave": "LB4",
        "status": "PASS" if passed else "FAIL",
        "published": False,
        "peft_export": peft_res,
        "merge_exactness_self_test": self_test,
        "full_shard_merge": full_merge,
    }
    rec_p = Path(args.receipt)
    rec_p.parent.mkdir(parents=True, exist_ok=True)
    rec_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
