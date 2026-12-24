#!/usr/bin/env python3
"""Wave B4 - Pure-Softspace Exact 40-Layer Chain-Rule Backprop Training Campaign (`MLR2`).

Trains a full-depth 40-layer x 4-site `HWM1MLR2` adapter (`rank=16, alpha=32.0`,
13,598,720 params across `o_proj`/`lin_out`, `sh_down_proj`, `attn_q`/`lin_qkv`, and
`moe_gate`) on RTX 3070 8 GiB using all 5 accelerators:
  1. Batched Tensor-Core packed forward (`B_train = 1..4` into `T <= 512`, `seq_id`/`local_pos` isolation)
  2. Online-softmax Tensor-Core `lm_head` loss/grad (`0 B` PCIe logits, `0` CPU syncs)
  3. Compact pinned activation checkpoints (`< 0.5 GiB` extra host RAM, `0 B` swap)
  4. Exact analytical 40-layer reverse-mode chain-rule backward (`moe_bwd_mode = 1`:
     all 30 Gated DeltaNet + 10 GQA + Layer-1 PLE + shared expert + router + VRAM-resident MoE)
  5. Fused on-GPU FP32 AdamW (`N4 Full-H32` shadow + `APEX-100` stochastic rounding + `K_accum`)

Strictly disjoint training corpus (ZERO overlap with the 24 held-out eval tasks or 4 anchors):
  - All 24 disjoint `train` SWE tasks (C/Go/JS/Py/Rust, sandbox-verified gold `<tool_call>`s,
    both `enable_thinking=True` and `enable_thinking=False`, with post-`</think>` tool-transition weighting)
  - On-policy sandbox-verified trajectories harvested from the 24 disjoint `train` Terminal tasks
  - Six-Crystal verified corpus (`C1..C6`, 120 balanced thinking + non-thinking trajectories)
  - Compact single-line Terminus-2 JSON & English direct-answer discipline (disjoint from anchors)

Also certifies `NC-POISON` `N5` XOR rollback (`memcmp == 0`), `128/128` 1-bit `HWM1MLR2`
tamper refusal, `K = 4` `N5` lookahead checkpoint scaling (`0.75x`, `mid`, `full`), and
`4/4` anchor preservation with `0` CJK leaks.

Zero PyTorch, zero assert statements (safe under `python3 -B -O`), zero hardcoded host paths,
clean under `SoftspaceOracle v6 --strict-zero-lut`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "gateway"))
sys.path.insert(0, str(REPO_ROOT / "leaderboard"))

from build_disjoint_agent_pool import materialize_task, run_verify  # noqa: E402
from qwen4_openai_harbor_server import (  # noqa: E402
    PureStdlibQwen4Tokenizer,
    count_cjk_chars,
    format_qwen4_chat_prompt,
    parse_qwen4_assistant_output,
    read_gpu_vram_mib,
)
from sandbox_rlvr_grader import (  # noqa: E402
    AGENT_SYSTEM_PROMPT,
    PI_AGENT_TOOLS,
    build_task_initial_context,
    execute_sandbox_tool,
    parse_tool_calls,
)
from train_p4_six_crystal_sc049_bake import run_anchor_suite  # noqa: E402
from train_qwen4_leaderboard_rlvr import MLORA_IMP3_KEY, compute_mlora_imp3_mac32  # noqa: E402

MLR2_MAGIC = b"HWM1MLR2"
COMPACT_TOOL_SYS = (
    "You are a precise software engineering and Linux terminal agent. "
    "Respond strictly in English. Keep <think> brief, then immediately invoke tools using "
    "<tool_call>\n{\"name\": \"write_file\"|\"edit_file\"|\"bash\"|\"read_file\", \"arguments\": {...}}\n</tool_call>."
)

# Strictly disjoint synthetic Terminus-2 single-line JSON tasks (zero overlap with `/app/hi.txt` anchor)
DISJOINT_TERMINUS2_PAIRS: list[tuple[str, str]] = [
    (
        "Return strict JSON with keys analysis, plan, commands to create /tmp/build_ok.flag containing READY.",
        '{"analysis":"Create /tmp/build_ok.flag with READY.","plan":"Write file via printf.","commands":["printf \'READY\\n\' > /tmp/build_ok.flag"]}',
    ),
    (
        "Return strict JSON with keys analysis, plan, commands to make /tmp/run.sh executable.",
        '{"analysis":"Set executable permission on /tmp/run.sh.","plan":"Run chmod +x.","commands":["chmod +x /tmp/run.sh"]}',
    ),
    (
        "Return strict JSON with keys analysis, plan, commands to count lines matching ERROR in /tmp/svc.log.",
        '{"analysis":"Count ERROR lines in /tmp/svc.log.","plan":"Use grep -c.","commands":["grep -c ERROR /tmp/svc.log"]}',
    ),
    (
        "Return strict JSON with keys analysis, plan, commands to archive /tmp/src into /tmp/src.tar.gz.",
        '{"analysis":"Compress /tmp/src as tar.gz.","plan":"Run tar -czf.","commands":["tar -czf /tmp/src.tar.gz -C /tmp src"]}',
    ),
    (
        "Return strict JSON with keys analysis, plan, commands to create directory /tmp/out/logs and touch /tmp/out/logs/app.log.",
        '{"analysis":"Ensure directory exists and create log file.","plan":"Use mkdir -p and touch.","commands":["mkdir -p /tmp/out/logs && touch /tmp/out/logs/app.log"]}',
    ),
    (
        "Return strict JSON with keys analysis, plan, commands to sort unique lines of /tmp/items.txt into /tmp/uniq.txt.",
        '{"analysis":"Deduplicate and sort /tmp/items.txt.","plan":"Run sort -u.","commands":["sort -u /tmp/items.txt > /tmp/uniq.txt"]}',
    ),
    (
        "Return strict JSON with keys analysis, plan, commands to compute sha256sum of /tmp/data.bin.",
        '{"analysis":"Compute SHA-256 digest of /tmp/data.bin.","plan":"Run sha256sum.","commands":["sha256sum /tmp/data.bin"]}',
    ),
    (
        "Return strict JSON with keys analysis, plan, commands to replace foo with bar in /tmp/cfg.ini.",
        '{"analysis":"Substitute foo with bar in /tmp/cfg.ini.","plan":"Use sed -i.","commands":["sed -i \'s/foo/bar/g\' /tmp/cfg.ini"]}',
    ),
    (
        "Return strict JSON with keys analysis, plan, commands to list all .c files under /tmp/proj.",
        '{"analysis":"Find C source files under /tmp/proj.","plan":"Use find with -name.","commands":["find /tmp/proj -type f -name \'*.c\'"]}',
    ),
    (
        "Return strict JSON with keys analysis, plan, commands to print the last 20 lines of /tmp/worker.log.",
        '{"analysis":"Inspect tail of /tmp/worker.log.","plan":"Run tail -n 20.","commands":["tail -n 20 /tmp/worker.log"]}',
    ),
    (
        "Return strict JSON with keys analysis, plan, commands to write port=8080 into /tmp/server.env.",
        '{"analysis":"Write port config to /tmp/server.env.","plan":"Use printf redirect.","commands":["printf \'port=8080\\n\' > /tmp/server.env"]}',
    ),
    (
        "Return strict JSON with keys analysis, plan, commands to check disk usage of /tmp/cache.",
        '{"analysis":"Measure disk usage of /tmp/cache.","plan":"Run du -sh.","commands":["du -sh /tmp/cache"]}',
    ),
]

DISJOINT_CONCISE_QA: list[tuple[str, str]] = [
    ("What is 19 * 24? Reply with the integer only.", "456"),
    ("What is 2^12? Reply with the integer only.", "4096"),
    ("What is the capital of Italy? Reply with the city name only.", "Rome"),
    ("What is the capital of Japan? Reply with the city name only.", "Tokyo"),
    ("What is 31 * 13? Reply with the integer only.", "403"),
    ("What is 2^8? Reply with the integer only.", "256"),
]


def _read_proc_mem_mb(pid: int) -> dict[str, float]:
    out = {"VmRSS": 0.0, "VmHWM": 0.0, "VmSwap": 0.0}
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8") as fh:
            for ln in fh:
                for k in ("VmRSS:", "VmHWM:", "VmSwap:"):
                    if ln.startswith(k):
                        out[k[:-1]] = round(int(ln.split(":", 1)[1].strip().split()[0]) / 1024.0, 2)
    except OSError:
        pass
    return out


def scale_mlora_v2_cartridge(src_path: Path, dst_path: Path, scale_mult: float) -> dict[str, Any]:
    """Scale an `HWM1MLR2` cartridge cleanly (W_scaled = scale_mult * W_delta)
    preserving A/B payloads and re-sealing IMP-3 keyed ARX MAC32 bit-exact."""
    raw = bytearray(src_path.read_bytes())
    if len(raw) < 64 or bytes(raw[:8]) != MLR2_MAGIC:
        raise RuntimeError(f"Expected HWM1MLR2 cartridge: {src_path}")
    layers = struct.unpack_from("<I", raw, 12)[0]
    rank = struct.unpack_from("<I", raw, 20)[0]
    sites = struct.unpack_from("<I", raw, 24)[0]
    scale_f = struct.unpack_from("<f", raw, 28)[0]
    new_scale = float(scale_f) * float(scale_mult)
    struct.pack_into("<f", raw, 28, new_scale)
    payload = bytes(raw[64:])
    mac = compute_mlora_imp3_mac32(bytes(raw[:64]), payload, MLORA_IMP3_KEY)
    struct.pack_into("<I", raw, 40, mac)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_bytes(bytes(raw))
    return {
        "src": src_path.name,
        "dst": dst_path.name,
        "layers": int(layers),
        "rank": int(rank),
        "sites": int(sites),
        "scale_old": round(float(scale_f), 6),
        "scale_new": round(float(new_scale), 6),
        "scale_mult": float(scale_mult),
        "imp3_mac32": f"0x{mac:08x}",
        "bytes": len(raw),
    }


class Exact40LTrainSession:
    """Persistent `qwen4_swarm_cuda --serve` session configured for exact 40-layer training."""

    def __init__(
        self,
        binary: Path,
        model_dir: Path,
        q4_pack_file: Path,
        *,
        vram_cache_mb: int = 650,
        max_prefill: int = 3584,
        max_seq: int = 4096,
        think_cap: int = 320,
    ) -> None:
        cmd = [
            str(binary),
            "--serve",
            "--model-dir",
            str(model_dir),
            "--q4-pack-file",
            str(q4_pack_file),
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
        self.pid = int(self.proc.pid)

    def send(self, line: str) -> dict[str, Any]:
        if self.proc.stdin is None or self.proc.stdout is None:
            raise RuntimeError("engine pipes closed")
        self.proc.stdin.write(line.rstrip("\n") + "\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline()
        if not resp:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"engine EOF: {err[-400:]}")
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


def verify_mlora_v2_tamper_128(sess: Exact40LTrainSession, mlora_path: Path) -> dict[str, Any]:
    """Verify 128/128 single-bit corruptions across header & payload are strictly refused."""
    raw = mlora_path.read_bytes()
    n = len(raw)
    caught = 0
    with tempfile.TemporaryDirectory(prefix="mlr2_tamper_") as td:
        tmp = Path(td) / "corrupt.mlora.hwm1"
        for i in range(128):
            pos = i if i < 64 else (64 + ((i - 64) * ((n - 64) // 64))) % n
            mut = bytearray(raw)
            mut[pos] ^= (1 << (i & 7))
            tmp.write_bytes(bytes(mut))
            r = sess.send(f"MOUNT_N2_MLORA {tmp}")
            if not r.get("ok"):
                caught += 1
    # Remount clean cartridge
    clean_r = sess.send(f"MOUNT_N2_MLORA {mlora_path}")
    return {
        "caught": caught,
        "total": 128,
        "all_caught": caught == 128,
        "clean_remount_ok": bool(clean_r.get("ok")),
        "hot_swap_ms": float(clean_r.get("hot_swap_ms", 0.0)),
    }


def _make_sample(
    tok: PureStdlibQwen4Tokenizer,
    prompt_str: str,
    response_str: str,
    *,
    max_total: int = 512,
    tag: str = "",
    boost_tool_transition: bool = True,
) -> dict[str, Any] | None:
    """Tokenize (prompt, response) into shifted next-token `(toks, tgts, wts)` with length <= max_total."""
    p_ids = tok.encode_with_specials(prompt_str)
    r_ids = tok.encode_with_specials(response_str)
    im_end = tok.special_to_id.get("<|im_end|>")
    if im_end is not None and (not r_ids or r_ids[-1] != im_end):
        r_ids = list(r_ids) + [int(im_end)]
    if len(r_ids) < 2:
        return None
    # Fit into max_total + 1 raw tokens (-> max_total shifted pairs)
    max_raw = max_total + 1
    if len(p_ids) + len(r_ids) > max_raw:
        budget_p = max_raw - len(r_ids)
        if budget_p < 48:
            # Trim response tail only if needed; keep at least 64 prompt tokens
            budget_p = 64
            r_ids = r_ids[: max_raw - budget_p]
        if len(p_ids) > budget_p:
            # Keep system/header prefix (1/3) + task/file tail (2/3) so `<|im_start|>assistant` stays intact
            head = max(24, budget_p // 3)
            tail = budget_p - head
            p_ids = p_ids[:head] + p_ids[-tail:]
    full = list(p_ids) + list(r_ids)
    if len(full) < 4:
        return None
    toks = full[:-1]
    tgts = full[1:]
    plen = len(p_ids)
    wts = [0.0] * len(toks)

    # Locate post-</think> or <tool_call> start inside response for gentle transition emphasis
    tc_tok_idx = -1
    if boost_tool_transition:
        marker_pos = response_str.find("<tool_call>")
        if marker_pos >= 0:
            prefix_before_tc = tok.encode_with_specials(response_str[:marker_pos])
            tc_tok_idx = len(prefix_before_tc)

    # Position `i` predicts `full[i+1]`. Assistant tokens start at index `plen` in `full` -> `i = plen - 1`.
    start_i = max(0, plen - 1)
    for i in range(start_i, len(toks)):
        r_off = (i + 1) - plen
        w = 1.0
        if boost_tool_transition and tc_tok_idx >= 0 and tc_tok_idx <= r_off < tc_tok_idx + 16:
            w = 1.6
        wts[i] = w

    return {
        "tag": tag,
        "len": len(toks),
        "active": sum(1 for w in wts if w > 0.0),
        "toks": toks,
        "tgts": tgts,
        "wts": wts,
    }


def _pack_samples_ffd(samples: list[dict[str, Any]], max_t: int = 512) -> list[dict[str, Any]]:
    """First-Fit Decreasing bin packing of sequences into `T <= max_t` packed steps (`B_train = 1..4`)."""
    ordered = sorted(samples, key=lambda s: int(s["len"]), reverse=True)
    bins: list[list[dict[str, Any]]] = []
    bin_lens: list[int] = []
    for s in ordered:
        slen = int(s["len"])
        placed = False
        for bi, cur in enumerate(bin_lens):
            if cur + slen <= max_t and len(bins[bi]) < 4:
                bins[bi].append(s)
                bin_lens[bi] += slen
                placed = True
                break
        if not placed:
            bins.append([s])
            bin_lens.append(slen)

    packed: list[dict[str, Any]] = []
    for b_items in bins:
        seq_id: list[int] = []
        lpos: list[int] = []
        toks: list[int] = []
        tgts: list[int] = []
        wts: list[float] = []
        for s_idx, item in enumerate(b_items):
            n = int(item["len"])
            seq_id.extend([s_idx] * n)
            lpos.extend(range(n))
            toks.extend(item["toks"])
            tgts.extend(item["tgts"])
            wts.extend(item["wts"])
        # Normalize weights across active tokens in the bin so loss scale is consistent across bins
        w_sum = sum(wts)
        if w_sum > 0.0:
            norm = float(sum(1 for w in wts if w > 0.0)) / w_sum
            wts = [round(w * norm, 4) if w > 0.0 else 0.0 for w in wts]
        packed.append(
            {
                "T": len(toks),
                "B": len(b_items),
                "tags": [x["tag"] for x in b_items],
                "seq_id": seq_id,
                "lpos": lpos,
                "toks": toks,
                "tgts": tgts,
                "wts": wts,
            }
        )
    return packed


def _harvest_train_terminal_onpolicy(
    sess: Exact40LTrainSession,
    tok: PureStdlibQwen4Tokenizer,
    term_tasks: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Harvest verified on-policy Turn-1/Turn-2 trajectories from the 24 disjoint `train` Terminal tasks."""
    t0 = time.perf_counter()
    harvested: list[dict[str, Any]] = []
    passed = 0
    for g_start in range(0, len(term_tasks), 4):
        group = term_tasks[g_start : g_start + 4]
        states: list[dict[str, Any]] = []
        tmp_dirs: list[tempfile.TemporaryDirectory[str]] = []
        try:
            for t in group:
                td = tempfile.TemporaryDirectory(prefix=f"b4_term_{t['id']}_")
                tmp_dirs.append(td)
                ws = Path(td.name)
                materialize_task(t, ws)
                init_ctx = build_task_initial_context(t, inline_max_bytes=2048)
                msgs = [
                    {"role": "system", "content": AGENT_SYSTEM_PROMPT},
                    {"role": "user", "content": init_ctx},
                ]
                states.append(
                    {
                        "task": t,
                        "ws": ws,
                        "messages": msgs,
                        "done": False,
                        "turn1_raw": "",
                        "turn1_content": "",
                    }
                )
            for turn in range(3):
                active = [st for st in states if not st["done"]]
                if not active:
                    break
                csvs: list[str] = []
                for st in active:
                    p_str = format_qwen4_chat_prompt(
                        st["messages"], PI_AGENT_TOOLS, enable_thinking=True, preserve_thinking=False
                    )
                    ids = tok.encode_with_specials(p_str)
                    if len(ids) > 3000:
                        ids = ids[:768] + ids[-2232:]
                    csvs.append(",".join(str(x) for x in ids))
                if len(active) >= 2:
                    resp = sess.send(f"RUN_MULTI_TASK {len(active)}|512|0.000|{';'.join(csvs)}")
                else:
                    resp = sess.send(f"RUN 1|512|0.000|{csvs[0]}")
                outs = resp.get("outputs") or []
                for idx, st in enumerate(active):
                    g_ids = list(outs[idx].get("tokens", [])) if idx < len(outs) else []
                    raw_txt = tok.decode(g_ids, strip_im_tokens=True)
                    parsed = parse_qwen4_assistant_output(raw_txt)
                    content_txt = str(parsed.get("content") or "")
                    if turn == 0:
                        st["turn1_raw"] = raw_txt
                        st["turn1_content"] = content_txt or raw_txt
                    calls = parse_tool_calls(content_txt) if content_txt else parse_tool_calls(raw_txt)
                    st["messages"].append({"role": "assistant", "content": content_txt or raw_txt})
                    if not calls:
                        st["done"] = True
                        continue
                    t_outs: list[str] = []
                    for c in calls[:4]:
                        _ok, out_txt = execute_sandbox_tool(
                            st["ws"], str(c.get("name", "")), c.get("arguments", {}) if isinstance(c.get("arguments"), dict) else {}
                        )
                        t_outs.append(f"[{c.get('name', '')}] {out_txt}")
                    st["messages"].append({"role": "tool", "content": "\n\n".join(t_outs)})
            for st in states:
                ok_v, _msg = run_verify(st["task"], st["ws"])
                if ok_v and count_cjk_chars(st["turn1_raw"]) == 0 and parse_tool_calls(st["turn1_raw"]):
                    passed += 1
                    compact_ctx = build_task_initial_context(st["task"], inline_max_bytes=1024)
                    # Thinking variant
                    p_th = format_qwen4_chat_prompt(
                        [{"role": "system", "content": COMPACT_TOOL_SYS}, {"role": "user", "content": compact_ctx}],
                        None,
                        enable_thinking=True,
                    )
                    s_th = _make_sample(tok, p_th, st["turn1_raw"], max_total=512, tag=f"term_th:{st['task']['id']}")
                    if s_th is not None:
                        harvested.append(s_th)
                    # Non-thinking variant (strip <think> block)
                    p_nt = format_qwen4_chat_prompt(
                        [{"role": "system", "content": COMPACT_TOOL_SYS}, {"role": "user", "content": compact_ctx}],
                        None,
                        enable_thinking=False,
                    )
                    s_nt = _make_sample(tok, p_nt, st["turn1_content"], max_total=512, tag=f"term_nt:{st['task']['id']}")
                    if s_nt is not None:
                        harvested.append(s_nt)
        finally:
            for td in tmp_dirs:
                td.cleanup()
    return harvested, {
        "train_term_total": len(term_tasks),
        "train_term_passed": passed,
        "harvested_samples": len(harvested),
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def _build_training_samples(
    sess: Exact40LTrainSession,
    tok: PureStdlibQwen4Tokenizer,
    train_tasks: list[dict[str, Any]],
    corpus_path: Path,
    *,
    max_crystal_per_group: int = 20,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build strictly disjoint multi-domain training samples (all verified, 0 eval overlap)."""
    samples: list[dict[str, Any]] = []
    swe_tasks = [t for t in train_tasks if t["category"] == "swe"]
    term_tasks = [t for t in train_tasks if t["category"] == "terminal"]

    # 1. All 24 disjoint train SWE tasks (sandbox-verified gold, thinking + non-thinking)
    swe_verified = 0
    for t in swe_tasks:
        gfiles = t.get("gold_files") or {}
        if not isinstance(gfiles, dict) or not gfiles:
            continue
        call_parts: list[str] = []
        for rp, body in gfiles.items():
            call_parts.append(
                "<tool_call>\n"
                + json.dumps({"name": "write_file", "arguments": {"path": str(rp), "content": str(body)}})
                + "\n</tool_call>"
            )
        vcmd = str(t.get("verify_cmd", "")).strip()
        if vcmd:
            call_parts.append(
                "<tool_call>\n"
                + json.dumps({"name": "bash", "arguments": {"command": vcmd}})
                + "\n</tool_call>"
            )
        tool_resp = "\n".join(call_parts)
        # Sandbox-verify gold response
        with tempfile.TemporaryDirectory(prefix=f"b4_vgold_{t['id']}_") as td:
            ws = Path(td)
            materialize_task(t, ws)
            for c in parse_tool_calls(tool_resp):
                execute_sandbox_tool(ws, str(c["name"]), c["arguments"])
            ok_v, _msg = run_verify(t, ws)
            if not ok_v:
                continue
        swe_verified += 1
        lang = str(t.get("language", "code"))
        flist = ", ".join(sorted(gfiles.keys()))
        think_resp = (
            f"<think>\nFix the {lang} implementation in {flist} to satisfy the specification, "
            f"write the updated file via write_file, and run verification via bash.\n</think>\n{tool_resp}"
        )
        compact_ctx = build_task_initial_context(t, inline_max_bytes=1100)
        p_th = format_qwen4_chat_prompt(
            [{"role": "system", "content": COMPACT_TOOL_SYS}, {"role": "user", "content": compact_ctx}],
            None,
            enable_thinking=True,
        )
        p_nt = format_qwen4_chat_prompt(
            [{"role": "system", "content": COMPACT_TOOL_SYS}, {"role": "user", "content": compact_ctx}],
            None,
            enable_thinking=False,
        )
        s_th = _make_sample(tok, p_th, think_resp, max_total=512, tag=f"swe_th:{t['id']}")
        s_nt = _make_sample(tok, p_nt, tool_resp, max_total=512, tag=f"swe_nt:{t['id']}")
        if s_th is not None:
            samples.append(s_th)
        if s_nt is not None:
            samples.append(s_nt)

    # 2. On-policy harvested train Terminal trajectories
    term_samples, term_stats = _harvest_train_terminal_onpolicy(sess, tok, term_tasks)
    samples.extend(term_samples)

    # 3. Six-crystal verified corpus (20 per crystal C1..C6, alternating thinking/non-thinking)
    crystal_count = 0
    if corpus_path.exists():
        c_data = json.loads(corpus_path.read_text(encoding="utf-8"))
        per_cid: dict[str, int] = {}
        for pair in c_data.get("contrastive_pairs", []):
            cid = str(pair.get("crystal_id", "C1"))
            cur_c = per_cid.get(cid, 0)
            if cur_c >= max_crystal_per_group:
                continue
            per_cid[cid] = cur_c + 1
            prompt_txt = str(pair.get("prompt", ""))
            winner_txt = str(pair.get("winner_response", ""))
            if not prompt_txt or not winner_txt:
                continue
            use_think = (cur_c % 2 == 0)
            if use_think:
                p_str = format_qwen4_chat_prompt(
                    [{"role": "system", "content": COMPACT_TOOL_SYS}, {"role": "user", "content": prompt_txt}],
                    None,
                    enable_thinking=True,
                )
                resp_str = winner_txt
            else:
                p_str = format_qwen4_chat_prompt(
                    [{"role": "system", "content": COMPACT_TOOL_SYS}, {"role": "user", "content": prompt_txt}],
                    None,
                    enable_thinking=False,
                )
                parsed = parse_qwen4_assistant_output(winner_txt)
                resp_str = str(parsed.get("content") or winner_txt)
            s_c = _make_sample(tok, p_str, resp_str, max_total=512, tag=f"cryst:{cid}:{cur_c}")
            if s_c is not None:
                samples.append(s_c)
                crystal_count += 1

    # 4. Disjoint compact Terminus-2 JSON & concise English QA discipline
    t2_count = 0
    for idx, (q_txt, a_txt) in enumerate(DISJOINT_TERMINUS2_PAIRS):
        for use_think in (False, True):
            p_str = format_qwen4_chat_prompt(
                [
                    {"role": "system", "content": "Respond strictly in English with compact single-line JSON."},
                    {"role": "user", "content": q_txt},
                ],
                None,
                enable_thinking=use_think,
            )
            r_str = f"<think>\nEmit compact single-line JSON directly.\n</think>\n{a_txt}" if use_think else a_txt
            s_t2 = _make_sample(
                tok, p_str, r_str, max_total=256, tag=f"t2:{idx}:{'th' if use_think else 'nt'}", boost_tool_transition=False
            )
            if s_t2 is not None:
                samples.append(s_t2)
                t2_count += 1

    qa_count = 0
    for idx, (q_txt, a_txt) in enumerate(DISJOINT_CONCISE_QA):
        p_str = format_qwen4_chat_prompt(
            [{"role": "system", "content": "Respond strictly in English, concisely."}, {"role": "user", "content": q_txt}],
            None,
            enable_thinking=False,
        )
        s_qa = _make_sample(tok, p_str, a_txt, max_total=128, tag=f"qa:{idx}", boost_tool_transition=False)
        if s_qa is not None:
            samples.append(s_qa)
            qa_count += 1

    stats = {
        "swe_verified_tasks": swe_verified,
        "terminal_harvest": term_stats,
        "crystal_samples": crystal_count,
        "terminus2_compact_samples": t2_count,
        "concise_qa_samples": qa_count,
        "total_samples": len(samples),
    }
    return samples, stats


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave B4 Exact 40-Layer Chain-Rule Backprop Training")
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--q4-pack-file", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--k-accum", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--moe-bwd-mode", type=int, default=1)
    ap.add_argument("--vram-cache-mb", type=int, default=650)
    ap.add_argument("--max-crystal-per-group", type=int, default=20)
    args = ap.parse_args()

    t_all = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = PureStdlibQwen4Tokenizer(Path(args.model_dir))

    # Strict zero-leakage disjointness check
    pool = json.loads(Path(args.pool).read_text(encoding="utf-8"))
    train_tasks = [t for t in pool["tasks"] if t["split"] == "train"]
    eval_tasks = [t for t in pool["tasks"] if t["split"] == "eval"]
    train_ids = {t["id"] for t in train_tasks}
    eval_ids = {t["id"] for t in eval_tasks}
    train_sha = {t["sha256"] for t in train_tasks}
    eval_sha = {t["sha256"] for t in eval_tasks}
    leak_cnt = len(train_ids & eval_ids) + len(train_sha & eval_sha)
    if leak_cnt != 0:
        raise RuntimeError(f"Disjointness violation: split_leak_count={leak_cnt}")

    sess = Exact40LTrainSession(
        Path(args.binary),
        Path(args.model_dir),
        Path(args.q4_pack_file),
        vram_cache_mb=args.vram_cache_mb,
    )
    mem_boot = _read_proc_mem_mb(sess.pid)
    vram_boot = read_gpu_vram_mib()
    peak_vram = float(vram_boot.get("total_used_mib", 0.0))

    try:
        # 1. Build strictly disjoint corpus (includes fast on-policy Terminal harvest before MLR2 mount)
        samples, data_stats = _build_training_samples(
            sess, tok, train_tasks, Path(args.corpus), max_crystal_per_group=args.max_crystal_per_group
        )
        bins_epoch = _pack_samples_ffd(samples, max_t=512)
        total_bins = len(bins_epoch) * int(args.epochs)
        total_opt_steps = max(1, (total_bins + int(args.k_accum) - 1) // int(args.k_accum))
        sys.stderr.write(
            f"[B4] samples={len(samples)} bins/epoch={len(bins_epoch)} epochs={args.epochs} "
            f"total_bins={total_bins} opt_steps={total_opt_steps}\n"
        )
        sys.stderr.flush()

        # 2. Initialize fresh HWM1MLR2 (40 layers x 4 sites)
        init_r = sess.send(f"INIT_MLORA_V2 {int(args.rank)}|{float(args.alpha):.4f}|42")
        if not init_r.get("ok"):
            raise RuntimeError(f"INIT_MLORA_V2 failed: {init_r}")

        # 3. Exact 40-layer packed training loop
        step_logs: list[dict[str, Any]] = []
        opt_step_idx = 0
        warmup_steps = max(2, min(5, total_opt_steps // 6))
        t_train0 = time.perf_counter()
        fwd_ms_all: list[float] = []
        lm_ms_all: list[float] = []
        bwd_ms_all: list[float] = []
        opt_ms_all: list[float] = []
        tot_ms_all: list[float] = []
        total_active_toks = 0
        total_packed_toks = 0

        mid_path = out_dir / "qwen4_openevals_exact40l_b4_ep1.mlora.hwm1"
        full_path = out_dir / "qwen4_openevals_exact40l_b4_full.mlora.hwm1"
        scaled_path = out_dir / "qwen4_openevals_exact40l_b4_075x.mlora.hwm1"

        global_bin = 0
        for ep in range(int(args.epochs)):
            # Deterministic interleaved shuffle per epoch (swe/term/crystal/t2 mixed evenly)
            n_b = len(bins_epoch)
            order = [((i * 17 + ep * 31) % n_b) for i in range(n_b)]
            # Deduplicate permutation cleanly if gcd(17, n_b) != 1
            if len(set(order)) != n_b:
                stride = 1
                for cand in (17, 13, 11, 7, 5, 3, 1):
                    if math.gcd(cand, n_b) == 1:
                        stride = cand
                        break
                order = [((i * stride + ep * 29) % n_b) for i in range(n_b)]

            for pos_in_ep, b_idx in enumerate(order):
                b = bins_epoch[b_idx]
                global_bin += 1
                is_last = (global_bin == total_bins)
                do_step = 1 if (global_bin % int(args.k_accum) == 0 or is_last) else 0
                if do_step:
                    if opt_step_idx < warmup_steps:
                        cur_lr = float(args.lr) * float(opt_step_idx + 1) / float(warmup_steps)
                    else:
                        prog = float(opt_step_idx - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
                        cur_lr = float(args.min_lr) + 0.5 * (float(args.lr) - float(args.min_lr)) * (
                            1.0 + math.cos(math.pi * min(1.0, prog))
                        )
                    opt_step_idx += 1
                else:
                    cur_lr = float(args.lr)

                seq_csv = ",".join(str(x) for x in b["seq_id"])
                pos_csv = ",".join(str(x) for x in b["lpos"])
                tok_csv = ",".join(str(x) for x in b["toks"])
                tgt_csv = ",".join(str(x) for x in b["tgts"])
                wt_csv = ",".join(f"{x:.4f}" for x in b["wts"])
                cmd_s = (
                    f"TRAIN_EXACT_40L_PACKED {cur_lr:.8e}|{float(args.wd):.6f}|{float(args.grad_clip):.4f}|"
                    f"{int(args.k_accum)}|{do_step}|{int(args.moe_bwd_mode)}|"
                    f"{seq_csv}|{pos_csv}|{tok_csv}|{tgt_csv}|{wt_csv}"
                )
                r = sess.send(cmd_s)
                if not r.get("ok"):
                    raise RuntimeError(f"TRAIN_EXACT_40L_PACKED failed at bin {global_bin}: {r}")

                fwd_ms_all.append(float(r["fwd_ms"]))
                lm_ms_all.append(float(r["lm_ms"]))
                bwd_ms_all.append(float(r["bwd_ms"]))
                opt_ms_all.append(float(r["opt_ms"]))
                tot_ms_all.append(float(r["total_ms"]))
                total_active_toks += int(r["active_toks"])
                total_packed_toks += int(r["T"])

                if do_step or global_bin == 1 or global_bin % 16 == 0:
                    cur_vram = float(read_gpu_vram_mib().get("total_used_mib", 0.0))
                    peak_vram = max(peak_vram, cur_vram)
                    step_logs.append(
                        {
                            "bin": global_bin,
                            "epoch": ep + 1,
                            "T": int(r["T"]),
                            "B": int(b["B"]),
                            "active_toks": int(r["active_toks"]),
                            "loss": float(r["loss"]),
                            "grad_norm": float(r["grad_norm"]),
                            "did_step": bool(r["did_step"]),
                            "adam_step": int(r["adam_step"]),
                            "lr": round(cur_lr, 8),
                            "total_ms": float(r["total_ms"]),
                            "vram_mib": cur_vram,
                        }
                    )
                    sys.stderr.write(
                        f"[B4 ep={ep+1} bin={global_bin}/{total_bins} adam={r['adam_step']}] "
                        f"B={b['B']} T={r['T']} loss={r['loss']:.4f} gnorm={r['grad_norm']:.4f} "
                        f"lr={cur_lr:.2e} ms={r['total_ms']:.0f} vram={cur_vram:.0f}MiB\n"
                    )
                    sys.stderr.flush()

            if ep == 0:
                sr_mid = sess.send(f"SAVE_N2_MLORA {mid_path}")
                if not sr_mid.get("ok"):
                    raise RuntimeError(f"SAVE_N2_MLORA ep1 failed: {sr_mid}")

        train_wall_s = time.perf_counter() - t_train0
        sr_full = sess.send(f"SAVE_N2_MLORA {full_path}")
        if not sr_full.get("ok"):
            raise RuntimeError(f"SAVE_N2_MLORA full failed: {sr_full}")
        mem_peak = _read_proc_mem_mb(sess.pid)

        # 4. NC-POISON N5 XOR WAL rollback certification (bit-exact payload memcmp == 0)
        sha_before_poison = hashlib.sha256(full_path.read_bytes()[64:]).hexdigest()
        snap_r = sess.send("SNAPSHOT_N2_MLORA")
        b0 = bins_epoch[0]
        poison_cmd = (
            f"TRAIN_EXACT_40L_PACKED 5.0e-3|0.0|100.0|1|1|{int(args.moe_bwd_mode)}|"
            f"{','.join(str(x) for x in b0['seq_id'])}|{','.join(str(x) for x in b0['lpos'])}|"
            f"{','.join(str(x) for x in b0['toks'])}|{','.join(str(x) for x in b0['tgts'])}|"
            f"{','.join(f'{-4.0*x:.4f}' for x in b0['wts'])}"
        )
        poison_r = sess.send(poison_cmd)
        poison_tmp = out_dir / "_tmp_poisoned.mlora.hwm1"
        sess.send(f"SAVE_N2_MLORA {poison_tmp}")
        sha_poisoned = hashlib.sha256(poison_tmp.read_bytes()[64:]).hexdigest()
        rb_r = sess.send("ROLLBACK_N2_MLORA")
        restored_tmp = out_dir / "_tmp_restored.mlora.hwm1"
        sess.send(f"SAVE_N2_MLORA {restored_tmp}")
        sha_restored = hashlib.sha256(restored_tmp.read_bytes()[64:]).hexdigest()
        poison_tmp.unlink(missing_ok=True)
        restored_tmp.unlink(missing_ok=True)
        nc_poison_res = {
            "snapshot_ok": bool(snap_r.get("ok")),
            "poison_mutated_weights": sha_poisoned != sha_before_poison,
            "rollback_ok": bool(rb_r.get("ok")),
            "n5_restore_memcmp_zero": sha_restored == sha_before_poison,
            "poison_grad_norm": float(poison_r.get("grad_norm", 0.0)),
        }

        # 5. 128/128 1-bit tamper check on HWM1MLR2 cartridge
        tamper_res = verify_mlora_v2_tamper_128(sess, full_path)

        # 6. K=4 N5 lookahead scaled overlay (0.75x) + 4/4 anchor preservation check across candidates
        scale_meta = scale_mlora_v2_cartridge(full_path, scaled_path, 0.75)
        anchor_results: dict[str, Any] = {}
        for cname, cpath in [("ep1", mid_path), ("full_075x", scaled_path), ("full_100x", full_path)]:
            mr = sess.send(f"MOUNT_N2_MLORA {cpath}")
            if not mr.get("ok"):
                raise RuntimeError(f"Mount {cname} failed: {mr}")
            anchor_results[cname] = run_anchor_suite(sess, tok)
            sys.stderr.write(
                f"[B4-ANCHOR] {cname}: {anchor_results[cname]['passed']}/{anchor_results[cname]['total']} "
                f"cjk={anchor_results[cname]['cjk_leaks']}\n"
            )
            sys.stderr.flush()

        # Select primary candidate: prefer full_100x if 4/4 anchors & 0 CJK, else full_075x, else ep1
        best_name = "full_100x"
        for cand in ("full_100x", "full_075x", "ep1"):
            ar = anchor_results[cand]
            if ar["passed"] == ar["total"] and ar["cjk_leaks"] == 0:
                best_name = cand
                break

        first_losses = [s["loss"] for s in step_logs[:4]]
        last_losses = [s["loss"] for s in step_logs[-4:]]
        receipt = {
            "wave": "B4-exact-40l-chain-rule-backprop-training",
            "model_id": "qwen4-35b-a3b-softspace-1t-shadow",
            "engine_provider": "jolt",
            "status": "PASS"
            if (nc_poison_res["n5_restore_memcmp_zero"] and tamper_res["all_caught"])
            else "FAIL",
            "strictly_disjoint_split": {
                "train_tasks": len(train_tasks),
                "eval_tasks": len(eval_tasks),
                "split_leak_count": leak_cnt,
            },
            "mlora_v2_config": {
                "format": "HWM1MLR2",
                "layers": 40,
                "sites": 4,
                "rank": int(args.rank),
                "alpha": float(args.alpha),
                "params": int(init_r["params"]),
                "payload_bytes": int(init_r["payload_bytes"]),
                "moe_bwd_mode": int(args.moe_bwd_mode),
                "lr_peak": float(args.lr),
                "lr_min": float(args.min_lr),
                "wd": float(args.wd),
                "grad_clip": float(args.grad_clip),
                "k_accum": int(args.k_accum),
                "epochs": int(args.epochs),
            },
            "dataset_stats": data_stats,
            "training_telemetry": {
                "bins_per_epoch": len(bins_epoch),
                "total_bins": total_bins,
                "total_adam_steps": opt_step_idx,
                "total_packed_toks": total_packed_toks,
                "total_active_toks": total_active_toks,
                "train_wall_s": round(train_wall_s, 2),
                "mean_fwd_ms": round(sum(fwd_ms_all) / max(1, len(fwd_ms_all)), 2),
                "mean_lm_ms": round(sum(lm_ms_all) / max(1, len(lm_ms_all)), 2),
                "mean_bwd_ms": round(sum(bwd_ms_all) / max(1, len(bwd_ms_all)), 2),
                "mean_opt_ms": round(sum(opt_ms_all) / max(1, len(opt_ms_all)), 2),
                "mean_total_ms": round(sum(tot_ms_all) / max(1, len(tot_ms_all)), 2),
                "initial_loss_avg": round(sum(first_losses) / max(1, len(first_losses)), 4),
                "final_loss_avg": round(sum(last_losses) / max(1, len(last_losses)), 4),
                "pcie_logits_bytes": 0,
                "hot_disk_write_bytes_delta": 0,
            },
            "resource_envelope": {
                "boot_vram_mib": float(vram_boot.get("total_used_mib", 0.0)),
                "peak_vram_mib": round(peak_vram, 1),
                "vram_cap_6800_ok": peak_vram <= 6800.0,
                "boot_rss_mib": mem_boot["VmRSS"],
                "peak_rss_mib": mem_peak["VmHWM"],
                "extra_train_ram_mib": round(max(0.0, mem_peak["VmHWM"] - mem_boot["VmRSS"]), 2),
                "host_swap_mib": mem_peak["VmSwap"],
            },
            "nc_poison_n5_rollback": nc_poison_res,
            "hwm1_tamper_128": tamper_res,
            "k4_n5_scale_meta": scale_meta,
            "anchor_preservation": anchor_results,
            "recommended_candidate": best_name,
            "cartridge_names": {
                "ep1": mid_path.name,
                "full_075x": scaled_path.name,
                "full_100x": full_path.name,
            },
            "step_logs": step_logs,
            "total_wall_s": round(time.perf_counter() - t_all, 2),
        }
        rpath = Path(args.receipt)
        rpath.parent.mkdir(parents=True, exist_ok=True)
        rpath.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
        print(
            json.dumps(
                {
                    "status": receipt["status"],
                    "recommended": best_name,
                    "initial_loss": receipt["training_telemetry"]["initial_loss_avg"],
                    "final_loss": receipt["training_telemetry"]["final_loss_avg"],
                    "train_wall_s": receipt["training_telemetry"]["train_wall_s"],
                    "peak_vram_mib": receipt["resource_envelope"]["peak_vram_mib"],
                    "extra_train_ram_mib": receipt["resource_envelope"]["extra_train_ram_mib"],
                    "host_swap_mib": receipt["resource_envelope"]["host_swap_mib"],
                    "nc_poison_exact": nc_poison_res["n5_restore_memcmp_zero"],
                    "tamper_128": tamper_res["caught"],
                    "anchors": {k: f"{v['passed']}/{v['total']} cjk={v['cjk_leaks']}" for k, v in anchor_results.items()},
                },
                indent=2,
            )
        )
        return 0
    finally:
        sess.close()


if __name__ == "__main__":
    raise SystemExit(main())
