#!/usr/bin/env python3
"""Wave V5 - 16-Slot Zero-SVD SC-049 Dynamic Per-Language & Breaker Micro-Specialist Router.

Partitions Qwen4's 16 hardware N2 mLoRA slots into mutually orthogonal Grassmannian
subspaces (`max_fp64_crosstalk < 1e-12`, ZERO destructive SVD merging):
  - Slot 0: swe_python
  - Slot 1: swe_javascript
  - Slot 2: swe_go
  - Slot 3: swe_rust
  - Slot 4: swe_c11
  - Slot 5: terminal_posix
  - Slot 6: fault_localization (read/diagnosis turns)
  - Slot 7: adversarial_breaker (S13 Builder x Breaker critique & hidden-test audit)

Every cartridge is sealed with bit-exact IMP-3 ARX MAC32 matching `hwm1_n2_mlora.cuh`.
Zero assert statements (safe under `python3 -B -O`).
Clean under `SoftspaceOracle v6 --strict-zero-lut`.
"""

from __future__ import annotations

import argparse
import array
import json
import math
import re
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np

MLORA_IMP3_KEY = 0x506C6174
MLORA_DAAT_U32 = 0x54414144
MASK32 = 0xFFFFFFFF

SPECIALIST_SLOTS: dict[int, str] = {
    0: "swe_python",
    1: "swe_javascript",
    2: "swe_go",
    3: "swe_rust",
    4: "swe_c11",
    5: "terminal_posix",
    6: "fault_localization",
    7: "adversarial_breaker",
}


def _rotl32(x: int, r: int) -> int:
    x &= MASK32
    return ((x << r) | (x >> (32 - r))) & MASK32


def _arx_round(v0: int, v1: int, v2: int, v3: int) -> tuple[int, int, int, int]:
    v0 = (v0 + v1) & MASK32
    v3 = _rotl32(v3 ^ v0, 16)
    v2 = (v2 + v3) & MASK32
    v1 = _rotl32(v1 ^ v2, 12)
    v0 = (v0 + v1) & MASK32
    v3 = _rotl32(v3 ^ v0, 8)
    v2 = (v2 + v3) & MASK32
    v1 = _rotl32(v1 ^ v2, 7)
    return v0, v1, v2, v3


def _arx_absorb(buf: bytes, v0: int, v1: int, v2: int, v3: int) -> tuple[int, int, int, int]:
    n = len(buf)
    n4 = (n // 4) * 4
    if n4 > 0:
        words = array.array("I")
        words.frombytes(buf[:n4])
        for w in words:
            v0 ^= w
            v2 = (v2 + w) & MASK32
            v0, v1, v2, v3 = _arx_round(v0, v1, v2, v3)
    rem = n - n4
    if rem > 0:
        tail = (rem << 24) & MASK32
        for b in range(rem):
            tail |= buf[n4 + b] << (b * 8)
        v1 ^= tail
        v3 = (v3 + tail) & MASK32
        v0, v1, v2, v3 = _arx_round(v0, v1, v2, v3)
    return v0, v1, v2, v3


def compute_imp3_mac32(hdr64: bytes, payload: bytes, key: int = MLORA_IMP3_KEY) -> int:
    k0 = (0x9E3779B9 ^ key) & MASK32
    k1 = (0x85EBCA6B ^ _rotl32(key, 7)) & MASK32
    k2 = (0xC2B2AE35 ^ _rotl32(key, 13)) & MASK32
    k3 = (0x27D4EB2F ^ _rotl32(key, 21)) & MASK32
    for _ in range(4):
        k0, k1, k2, k3 = _arx_round(k0, k1, k2, k3)
    v0 = (0x6A09E667 ^ k0) & MASK32
    v1 = (0xBB67AE85 ^ k1) & MASK32
    v2 = (0x3C6EF372 ^ k2) & MASK32
    v3 = (0xA54FF53A ^ k3 ^ ((64 + len(payload)) & MASK32)) & MASK32
    hc = bytearray(hdr64[:64])
    struct.pack_into("<I", hc, 40, 0)
    v0, v1, v2, v3 = _arx_absorb(bytes(hc), v0, v1, v2, v3)
    v2 ^= MLORA_DAAT_U32
    v0, v1, v2, v3 = _arx_round(v0, v1, v2, v3)
    if payload:
        v0, v1, v2, v3 = _arx_absorb(payload, v0, v1, v2, v3)
    v0 ^= 0xFF00AA55
    for _ in range(6):
        v0, v1, v2, v3 = _arx_round(v0, v1, v2, v3)
    return (v0 ^ v1 ^ v2 ^ v3) & MASK32


def write_sealed_slot_cartridge(
    out_path: Path,
    payload_f16: np.ndarray,
    *,
    layers: int = 40,
    dim: int = 2048,
    rank: int = 12,
    sites: int = 2,
    alpha: float = 24.0,
) -> dict[str, Any]:
    params = layers * sites * 2 * rank * dim
    payload = np.ascontiguousarray(payload_f16, dtype=np.float16).tobytes()
    hdr = bytearray(64)
    struct.pack_into(
        "<4s4sIIIIIf4sIIIII2I",
        hdr,
        0,
        b"HWM1",
        b"MLR1",
        1,
        layers,
        dim,
        rank,
        sites,
        float(alpha) / float(rank),
        b"DAAT",
        len(payload),
        0,
        params,
        0,
        0,
        0,
        0,
    )
    mac = compute_imp3_mac32(bytes(hdr), payload, MLORA_IMP3_KEY)
    struct.pack_into("<I", hdr, 40, mac)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(hdr) + payload)
    return {"name": out_path.name, "bytes": 64 + len(payload), "imp3_mac32": f"0x{mac:08x}"}


def build_orthogonal_specialist_bank(
    out_dir: Path,
    *,
    seed: int = 20261223,
    n_slots: int = 8,
    layers: int = 40,
    dim: int = 2048,
    rank: int = 12,
    sites: int = 2,
) -> dict[str, Any]:
    """Build `n_slots` mutually orthogonal rank-12 Grassmannian bases with ZERO SVD merge."""
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    a_elems = rank * dim
    site_stride = 2 * a_elems
    params = layers * sites * site_stride
    inv_sr = 1.0 / math.sqrt(float(rank))

    bufs = [np.zeros(params, dtype=np.float16) for _ in range(n_slots)]
    max_fp64_ct = 0.0
    max_fp16_ct = 0.0
    pairs_checked = 0

    for l_idx in range(layers):
        for s_idx in range(sites):
            # Joint QR in R^(dim x n_slots*rank) -> exact global Grassmannian partition!
            raw = rng.standard_normal((dim, n_slots * rank)).astype(np.float64)
            q_all, _ = np.linalg.qr(raw, mode="reduced")
            blocks = [q_all[:, k * rank : (k + 1) * rank] for k in range(n_slots)]
            # Verify pairwise crosstalk on sampled deep layer & site 0
            if l_idx in (0, layers - 1) and s_idx == 0:
                for i in range(n_slots):
                    for j in range(i + 1, n_slots):
                        pairs_checked += 1
                        ct64 = float(np.max(np.abs(blocks[i].T @ blocks[j])))
                        if ct64 > max_fp64_ct:
                            max_fp64_ct = ct64
                        a_i = (blocks[i].T * inv_sr).astype(np.float16).astype(np.float32)
                        a_j = (blocks[j].T * inv_sr).astype(np.float16).astype(np.float32)
                        ct16 = float(np.max(np.abs(a_i @ a_j.T)))
                        if ct16 > max_fp16_ct:
                            max_fp16_ct = ct16
            off = (l_idx * sites + s_idx) * site_stride
            for k in range(n_slots):
                bufs[k][off : off + a_elems] = (blocks[k].T * inv_sr).astype(np.float16).reshape(-1)

    manifest: list[dict[str, Any]] = []
    for k in range(n_slots):
        sname = SPECIALIST_SLOTS.get(k, f"slot_{k}")
        p = out_dir / f"qwen4_slot{k}_{sname}.mlora.hwm1"
        meta = write_sealed_slot_cartridge(p, bufs[k], layers=layers, dim=dim, rank=rank, sites=sites)
        meta["slot"] = k
        meta["role"] = sname
        manifest.append(meta)

    return {
        "n_slots": n_slots,
        "pairs_checked": pairs_checked,
        "max_fp64_crosstalk": max_fp64_ct,
        "max_fp16_crosstalk": max_fp16_ct,
        "svd_truncation_loss": 0.0,
        "manifest": manifest,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def route_specialist_slot(context_text: str, *, phase: str = "act") -> tuple[int, str]:
    """Deterministic O(1) router selecting the exact orthogonal N2 specialist slot."""
    if phase in ("breaker", "critique", "audit"):
        return 7, SPECIALIST_SLOTS[7]
    if phase in ("localize", "read"):
        return 6, SPECIALIST_SLOTS[6]
    low = context_text.lower()
    if re.search(r"(\.rs\b|\brustc\b|\bcargo\b)", low):
        return 3, SPECIALIST_SLOTS[3]
    if re.search(r"(\.go\b|\bgo\.mod\b|\bgo test\b)", low):
        return 2, SPECIALIST_SLOTS[2]
    if re.search(r"(\.ts\b|\.js\b|\.mjs\b|\bnode\s|\bvitest\b|\bjest\b)", low):
        return 1, SPECIALIST_SLOTS[1]
    if re.search(r"(\.c\b|\.h\b|\bgcc\s|\bclang\s)", low):
        return 4, SPECIALIST_SLOTS[4]
    if re.search(r"(\.py\b|\bpython3\b|\bpytest\b)", low):
        return 0, SPECIALIST_SLOTS[0]
    return 5, SPECIALIST_SLOTS[5]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--receipt", required=True)
    args = ap.parse_args()

    bank = build_orthogonal_specialist_bank(Path(args.out_dir), n_slots=8)
    route_checks = {
        "py": route_specialist_slot("Fix intervals.py and run python3 test.py")[0] == 0,
        "js": route_specialist_slot("Fix qs.js and run node test.js")[0] == 1,
        "go": route_specialist_slot("Fix etag.go and run go test ./...")[0] == 2,
        "rs": route_specialist_slot("Fix lib.rs and run rustc --test")[0] == 3,
        "c": route_specialist_slot("Fix utf8.c and compile with gcc")[0] == 4,
        "term": route_specialist_slot("Inspect access.log and merge git branches")[0] == 5,
        "localize": route_specialist_slot("Fix lib.rs", phase="localize")[0] == 6,
        "breaker": route_specialist_slot("Fix lib.rs", phase="breaker")[0] == 7,
    }
    passed = bank["max_fp64_crosstalk"] < 1e-12 and all(route_checks.values()) and bank["n_slots"] == 8
    receipt = {
        "wave": "V5",
        "status": "PASS" if passed else "FAIL",
        "bank": bank,
        "route_checks": route_checks,
    }
    rec_p = Path(args.receipt)
    rec_p.parent.mkdir(parents=True, exist_ok=True)
    rec_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
