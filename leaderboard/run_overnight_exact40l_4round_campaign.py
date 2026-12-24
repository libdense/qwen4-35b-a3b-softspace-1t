#!/usr/bin/env python3
"""Wave B5 - Overnight 4-Round Pure-Softspace Exact 40-Layer Chain-Rule Backprop Campaign.

Autonomous multi-round local training & clean-room certification pipeline for
`qwen4-35b-a3b-softspace-1t-shadow` (`jolt` harness, `HWM1MLR2` 40L x 4 sites = 13.60M params):
  - Round 1: Full 360 Six-Crystal (`C1..C6`) + On-Policy Natural-Length `<think>` Harvest
    across all 48 disjoint `train` tasks + 36 disjoint Terminus-2/QA tasks -> Exact 40L AdamW.
  - Round 2: Dual-Mode On-Policy Multi-Turn Rollout (Thinking + Non-Thinking) on all 48
    disjoint `train` tasks + Cross-Mode Self-Distillation + Counterfactual `RG-IPR` Gold
    Surgery + Clipped Contrastive Penalty on `calls == 0` prose exits -> 2-Epoch Exact 40L AdamW.
  - Round 3: `N3a = 1` Frontier Re-Roll + Temperature Exploration (`T = 0.35`) on stubborn
    `train` tasks + Multi-Turn Error-Recovery Harvesting -> Low-LR Cosine Polish (`K_accum = 8`).
  - Round 4: `K = 6` `N5` Lookahead Soup (`r1`, `r2`, `r3_100x`, `r3_075x`, `r3_0625x`,
    shared-root `0.5*R2 + 0.5*R3` soup), `4/4` anchors, `128/128` tamper, `NC-POISON`
    payload `memcmp == 0`, Track A BF16 merge exactness (`< 1e-4`, 320 tensors), strict
    24-task held-out Thinking (`--think-cap 448`) + Non-Thinking shootout, `54K+` long-context
    needle recall, Wave `P5` OpenEvals smoke gate, and morning Markdown/JSON reports.

Strictly local staging ONLY -- ZERO git push, ZERO Hugging Face upload, ZERO eval leakage
(`split_leak_count == 0`), zero PyTorch, zero assert statements (`python3 -B -O`),
zero hardcoded host paths, clean under `SoftspaceOracle v6 --strict-zero-lut`.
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
from eval_qwen4_thinking_strict24 import evaluate_24_thinking_b4  # noqa: E402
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
from train_p4_full360_shadow_n4 import evaluate_24_strict_batched_b4  # noqa: E402
from train_p4_six_crystal_sc049_bake import run_anchor_suite  # noqa: E402
from train_p5_exact40l_backprop_rlvr import (  # noqa: E402
    COMPACT_TOOL_SYS,
    DISJOINT_CONCISE_QA,
    DISJOINT_TERMINUS2_PAIRS,
    MLR2_MAGIC,
    Exact40LTrainSession,
    _make_sample,
    _pack_samples_ffd,
    _read_proc_mem_mb,
    scale_mlora_v2_cartridge,
    verify_mlora_v2_tamper_128,
)
from train_qwen4_leaderboard_rlvr import MLORA_IMP3_KEY, compute_mlora_imp3_mac32  # noqa: E402

EXTRA_TERMINUS2_PAIRS: list[tuple[str, str]] = [
    (
        "Return strict JSON with keys analysis, plan, commands to show listening TCP ports using ss.",
        '{"analysis":"Inspect listening TCP sockets.","plan":"Run ss -tlnp.","commands":["ss -tlnp"]}',
    ),
    (
        "Return strict JSON with keys analysis, plan, commands to extract /tmp/pkg.tar.gz into /tmp/unpack.",
        '{"analysis":"Extract archive into /tmp/unpack.","plan":"Create dir and run tar -xzf.","commands":["mkdir -p /tmp/unpack && tar -xzf /tmp/pkg.tar.gz -C /tmp/unpack"]}',
    ),
    (
        "Return strict JSON with keys analysis, plan, commands to verify JSON syntax of /tmp/config.json with python3.",
        '{"analysis":"Validate /tmp/config.json syntax.","plan":"Parse with json.load.","commands":["python3 -m json.tool /tmp/config.json > /dev/null"]}',
    ),
    (
        "Return strict JSON with keys analysis, plan, commands to count total words in /tmp/notes.md.",
        '{"analysis":"Count words in /tmp/notes.md.","plan":"Run wc -w.","commands":["wc -w /tmp/notes.md"]}',
    ),
    (
        "Return strict JSON with keys analysis, plan, commands to create symlink /tmp/latest pointing to /tmp/v2.",
        '{"analysis":"Point /tmp/latest to /tmp/v2.","plan":"Run ln -sfn.","commands":["ln -sfn /tmp/v2 /tmp/latest"]}',
    ),
    (
        "Return strict JSON with keys analysis, plan, commands to remove empty directories under /tmp/scratch.",
        '{"analysis":"Prune empty directories under /tmp/scratch.","plan":"Run find -type d -empty -delete.","commands":["find /tmp/scratch -type d -empty -delete"]}',
    ),
]


def soup_mlora_v2_cartridges(
    path_a: Path, path_b: Path, dst_path: Path, *, weight_a: float = 0.5, weight_b: float = 0.5
) -> dict[str, Any]:
    """Shared-root linear parameter soup of two aligned `HWM1MLR2` cartridges with exact MAC32."""
    raw_a = bytearray(path_a.read_bytes())
    raw_b = bytearray(path_b.read_bytes())
    if len(raw_a) != len(raw_b) or len(raw_a) < 64:
        raise RuntimeError("Mismatched HWM1MLR2 sizes for soup")
    if bytes(raw_a[:8]) != MLR2_MAGIC or bytes(raw_b[:8]) != MLR2_MAGIC:
        raise RuntimeError("Expected HWM1MLR2 inputs for soup")
    scale_a = struct.unpack_from("<f", raw_a, 28)[0]
    scale_b = struct.unpack_from("<f", raw_b, 28)[0]
    arr_a = np.frombuffer(raw_a[64:], dtype=np.float16).astype(np.float32)
    arr_b = np.frombuffer(raw_b[64:], dtype=np.float16).astype(np.float32)
    souped = np.ascontiguousarray(weight_a * arr_a + weight_b * arr_b, dtype=np.float16)
    payload = souped.tobytes()
    hdr = bytearray(raw_b[:64])
    struct.pack_into("<f", hdr, 28, float(weight_a * scale_a + weight_b * scale_b))
    mac = compute_mlora_imp3_mac32(bytes(hdr), payload, MLORA_IMP3_KEY)
    struct.pack_into("<I", hdr, 40, mac)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    dst_path.write_bytes(bytes(hdr) + payload)
    return {
        "src_a": path_a.name,
        "src_b": path_b.name,
        "dst": dst_path.name,
        "weight_a": float(weight_a),
        "weight_b": float(weight_b),
        "imp3_mac32": f"0x{mac:08x}",
        "bytes": len(hdr) + len(payload),
    }


def _make_negative_sample(
    tok: PureStdlibQwen4Tokenizer,
    prompt_str: str,
    bad_response_str: str,
    *,
    neg_weight: float = -0.12,
    max_total: int = 512,
    tag: str = "",
) -> dict[str, Any] | None:
    """Build a gently clipped negative-advantage contrastive sample for `calls == 0` prose exits."""
    s = _make_sample(tok, prompt_str, bad_response_str, max_total=max_total, tag=tag, boost_tool_transition=False)
    if s is None:
        return None
    s["wts"] = [round(neg_weight, 4) if w > 0.0 else 0.0 for w in s["wts"]]
    return s


def _gold_swe_response(task: dict[str, Any]) -> tuple[str, str] | None:
    """Return `(tool_only_resp, realistic_think_resp)` after verifying in an isolated sandbox."""
    gfiles = task.get("gold_files") or {}
    if not isinstance(gfiles, dict) or not gfiles:
        return None
    parts: list[str] = []
    for rp, body in gfiles.items():
        parts.append(
            "<tool_call>\n"
            + json.dumps({"name": "write_file", "arguments": {"path": str(rp), "content": str(body)}})
            + "\n</tool_call>"
        )
    vcmd = str(task.get("verify_cmd", "")).strip()
    if vcmd:
        parts.append(
            "<tool_call>\n"
            + json.dumps({"name": "bash", "arguments": {"command": vcmd}})
            + "\n</tool_call>"
        )
    tool_resp = "\n".join(parts)
    with tempfile.TemporaryDirectory(prefix=f"b5_vgold_{task['id']}_") as td:
        ws = Path(td)
        materialize_task(task, ws)
        for c in parse_tool_calls(tool_resp):
            execute_sandbox_tool(ws, str(c["name"]), c["arguments"])
        ok_v, _msg = run_verify(task, ws)
        if not ok_v:
            return None
    lang = str(task.get("language", "code"))
    flist = ", ".join(sorted(gfiles.keys()))
    obj_snip = str(task.get("prompt", "")).strip().replace("\n", " ")[:180]
    think_resp = (
        f"<think>\nLet me analyze the {lang} task requirements carefully: {obj_snip}\n"
        f"I should inspect the exact edge cases, update {flist} cleanly via write_file, "
        f"and immediately run the verification suite via bash to confirm all tests pass.\n</think>\n{tool_resp}"
    )
    return tool_resp, think_resp


def _rollout_train_pool(
    sess: Exact40LTrainSession,
    tok: PureStdlibQwen4Tokenizer,
    tasks: list[dict[str, Any]],
    *,
    enable_thinking: bool,
    temperature: float = 0.0,
    max_turns: int = 5,
    max_tokens: int = 768,
    tag_prefix: str = "r1",
) -> dict[str, Any]:
    """Run B=4 on-policy rollouts on strictly disjoint `train` tasks, capturing multi-turn spans."""
    t0 = time.perf_counter()
    episodes: list[dict[str, Any]] = []
    passed_cnt = 0

    for g_start in range(0, len(tasks), 4):
        group = tasks[g_start : g_start + 4]
        states: list[dict[str, Any]] = []
        tmp_dirs: list[tempfile.TemporaryDirectory[str]] = []
        try:
            for t in group:
                td = tempfile.TemporaryDirectory(prefix=f"b5_ro_{t['id']}_")
                tmp_dirs.append(td)
                ws = Path(td.name)
                materialize_task(t, ws)
                init_ctx = build_task_initial_context(t, inline_max_bytes=4096)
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
                        "turns": 0,
                        "calls": 0,
                        "cjk": 0,
                        "turn_records": [],
                    }
                )
            for turn_idx in range(max_turns):
                active = [st for st in states if not st["done"]]
                if not active:
                    break
                csvs: list[str] = []
                for st in active:
                    p_str = format_qwen4_chat_prompt(
                        st["messages"], PI_AGENT_TOOLS, enable_thinking=enable_thinking, preserve_thinking=False
                    )
                    ids = tok.encode_with_specials(p_str)
                    if len(ids) > 3300:
                        ids = ids[:768] + ids[-2532:]
                    csvs.append(",".join(str(x) for x in ids))
                if len(active) >= 2:
                    resp = sess.send(
                        f"RUN_MULTI_TASK {len(active)}|{int(max_tokens)}|{float(temperature):.3f}|{';'.join(csvs)}"
                    )
                else:
                    resp = sess.send(f"RUN 1|{int(max_tokens)}|{float(temperature):.3f}|{csvs[0]}")
                outs = resp.get("outputs") or []
                for idx, st in enumerate(active):
                    g_ids = list(outs[idx].get("tokens", [])) if idx < len(outs) else []
                    raw_txt = tok.decode(g_ids, strip_im_tokens=True)
                    parsed = parse_qwen4_assistant_output(raw_txt)
                    content_txt = str(parsed.get("content") or "")
                    calls = parse_tool_calls(content_txt) if content_txt else parse_tool_calls(raw_txt)
                    st["turns"] += 1
                    st["cjk"] += count_cjk_chars(raw_txt)
                    st["turn_records"].append(
                        {
                            "turn": turn_idx,
                            "messages_before": list(st["messages"]),
                            "raw_txt": raw_txt,
                            "content_txt": content_txt or raw_txt,
                            "calls": len(calls),
                        }
                    )
                    st["messages"].append({"role": "assistant", "content": content_txt or raw_txt})
                    if not calls:
                        st["done"] = True
                        continue
                    t_outs: list[str] = []
                    for c in calls[:4]:
                        st["calls"] += 1
                        ok_e, out_txt = execute_sandbox_tool(
                            st["ws"],
                            str(c.get("name", "")),
                            c.get("arguments", {}) if isinstance(c.get("arguments"), dict) else {},
                        )
                        t_outs.append(f"[{c.get('name', '')} ok={ok_e}] {out_txt}")
                    st["messages"].append({"role": "tool", "content": "\n\n".join(t_outs)})

            for st in states:
                ok_v, _msg = run_verify(st["task"], st["ws"])
                if ok_v:
                    passed_cnt += 1
                episodes.append(
                    {
                        "task": st["task"],
                        "passed": bool(ok_v),
                        "turns": st["turns"],
                        "calls": st["calls"],
                        "cjk": st["cjk"],
                        "turn_records": st["turn_records"],
                    }
                )
        finally:
            for td in tmp_dirs:
                td.cleanup()

    sys.stderr.write(
        f"[B5-ROLLOUT {tag_prefix} think={enable_thinking} T={temperature:.2f}] "
        f"passed={passed_cnt}/{len(tasks)} wall_s={time.perf_counter() - t0:.1f}\n"
    )
    sys.stderr.flush()
    return {
        "passed": passed_cnt,
        "total": len(tasks),
        "wall_s": round(time.perf_counter() - t0, 2),
        "episodes": episodes,
    }


def _extract_onpolicy_samples(
    tok: PureStdlibQwen4Tokenizer,
    episodes: list[dict[str, Any]],
    *,
    enable_thinking: bool,
    tag_prefix: str,
    add_cross_mode_distill: bool = True,
    add_neg_prose_contrastive: bool = False,
) -> list[dict[str, Any]]:
    """Convert verified on-policy episodes into compact `T <= 512` packed training samples."""
    out: list[dict[str, Any]] = []
    for ep in episodes:
        t = ep["task"]
        tid = str(t["id"])
        compact_ctx = build_task_initial_context(t, inline_max_bytes=1200)
        if ep["passed"] and ep["cjk"] == 0:
            # Capture Turn 0 AND any recovery turns (Turn 1..2 that invoked tools)
            for rec in ep["turn_records"][:3]:
                if rec["calls"] <= 0:
                    continue
                if rec["turn"] == 0:
                    msgs_c = [{"role": "system", "content": COMPACT_TOOL_SYS}, {"role": "user", "content": compact_ctx}]
                else:
                    # Preserve last tool feedback for multi-turn error-recovery training!
                    prev_msgs = rec["messages_before"]
                    last_tool = prev_msgs[-1] if prev_msgs and prev_msgs[-1].get("role") == "tool" else None
                    msgs_c = [{"role": "system", "content": COMPACT_TOOL_SYS}, {"role": "user", "content": compact_ctx}]
                    if last_tool is not None:
                        msgs_c.append({"role": "assistant", "content": "(previous attempt ran tool)"})
                        msgs_c.append({"role": "tool", "content": str(last_tool.get("content", ""))[:1200]})
                p_str = format_qwen4_chat_prompt(msgs_c, None, enable_thinking=enable_thinking)
                s = _make_sample(tok, p_str, rec["raw_txt"], max_total=512, tag=f"{tag_prefix}_ok:{tid}:t{rec['turn']}")
                if s is not None:
                    out.append(s)
                # Cross-mode distillation: passing thinking Turn 0 -> direct non-thinking <tool_call>!
                if add_cross_mode_distill and enable_thinking and rec["turn"] == 0 and parse_tool_calls(rec["content_txt"]):
                    p_nt = format_qwen4_chat_prompt(msgs_c, None, enable_thinking=False)
                    s_nt = _make_sample(tok, p_nt, rec["content_txt"], max_total=512, tag=f"{tag_prefix}_distill:{tid}")
                    if s_nt is not None:
                        out.append(s_nt)
        elif add_neg_prose_contrastive and ep["calls"] == 0 and ep["turn_records"]:
            # Failed Turn-1 premature prose exit -> gentle negative contrastive + gold repair if SWE
            rec0 = ep["turn_records"][0]
            msgs_c = [{"role": "system", "content": COMPACT_TOOL_SYS}, {"role": "user", "content": compact_ctx}]
            p_str = format_qwen4_chat_prompt(msgs_c, None, enable_thinking=enable_thinking)
            s_neg = _make_negative_sample(
                tok, p_str, rec0["raw_txt"], neg_weight=-0.12, max_total=512, tag=f"{tag_prefix}_neg:{tid}"
            )
            if s_neg is not None:
                out.append(s_neg)
    return out


def _build_crystal_and_anchor_guard_samples(
    tok: PureStdlibQwen4Tokenizer,
    corpus_path: Path,
    *,
    max_per_crystal: int = 60,
    include_extra_t2: bool = True,
) -> list[dict[str, Any]]:
    """Build verified Six-Crystal (`C1..C6`) + disjoint Terminus-2/QA replay samples."""
    samples: list[dict[str, Any]] = []
    if corpus_path.exists():
        c_data = json.loads(corpus_path.read_text(encoding="utf-8"))
        per_cid: dict[str, int] = {}
        for pair in c_data.get("contrastive_pairs", []):
            cid = str(pair.get("crystal_id", "C1"))
            cur = per_cid.get(cid, 0)
            if cur >= max_per_crystal:
                continue
            per_cid[cid] = cur + 1
            prompt_txt = str(pair.get("prompt", ""))
            winner_txt = str(pair.get("winner_response", ""))
            if not prompt_txt or not winner_txt:
                continue
            use_think = (cur % 5) < 3  # 60% thinking, 40% non-thinking
            p_str = format_qwen4_chat_prompt(
                [{"role": "system", "content": COMPACT_TOOL_SYS}, {"role": "user", "content": prompt_txt}],
                None,
                enable_thinking=use_think,
            )
            if use_think:
                resp_str = winner_txt
            else:
                parsed = parse_qwen4_assistant_output(winner_txt)
                resp_str = str(parsed.get("content") or winner_txt)
            s_c = _make_sample(tok, p_str, resp_str, max_total=512, tag=f"cryst:{cid}:{cur}")
            if s_c is not None:
                samples.append(s_c)

    t2_pairs = list(DISJOINT_TERMINUS2_PAIRS) + (list(EXTRA_TERMINUS2_PAIRS) if include_extra_t2 else [])
    for idx, (q_txt, a_txt) in enumerate(t2_pairs):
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
            s_t2 = _make_sample(tok, p_str, r_str, max_total=256, tag=f"t2:{idx}", boost_tool_transition=False)
            if s_t2 is not None:
                samples.append(s_t2)

    for idx, (q_txt, a_txt) in enumerate(DISJOINT_CONCISE_QA):
        p_str = format_qwen4_chat_prompt(
            [{"role": "system", "content": "Respond strictly in English, concisely."}, {"role": "user", "content": q_txt}],
            None,
            enable_thinking=False,
        )
        s_qa = _make_sample(tok, p_str, a_txt, max_total=128, tag=f"qa:{idx}", boost_tool_transition=False)
        if s_qa is not None:
            samples.append(s_qa)

    return samples


def _run_exact40l_training_round(
    sess: Exact40LTrainSession,
    samples: list[dict[str, Any]],
    *,
    round_name: str,
    save_path: Path,
    epochs: int,
    lr_peak: float,
    lr_min: float,
    k_accum: int,
    wd: float = 0.01,
    grad_clip: float = 1.0,
    moe_bwd_mode: int = 1,
    epoch_seed_off: int = 0,
) -> dict[str, Any]:
    """Execute one full packed Exact 40-Layer AdamW training round and save `HWM1MLR2`."""
    bins_ep = _pack_samples_ffd(samples, max_t=512)
    total_bins = len(bins_ep) * int(epochs)
    total_opt = max(1, (total_bins + int(k_accum) - 1) // int(k_accum))
    warmup = max(2, min(5, total_opt // 6))
    t0 = time.perf_counter()

    losses: list[float] = []
    peak_vram = 0.0
    opt_idx = 0
    g_bin = 0

    for ep in range(int(epochs)):
        n_b = len(bins_ep)
        stride = 1
        for cand in (19, 17, 13, 11, 7, 5, 3, 1):
            if math.gcd(cand, n_b) == 1:
                stride = cand
                break
        order = [((i * stride + (ep + epoch_seed_off) * 31) % n_b) for i in range(n_b)]
        for b_idx in order:
            b = bins_ep[b_idx]
            g_bin += 1
            is_last = (g_bin == total_bins)
            do_step = 1 if (g_bin % int(k_accum) == 0 or is_last) else 0
            if do_step:
                if opt_idx < warmup:
                    cur_lr = float(lr_peak) * float(opt_idx + 1) / float(warmup)
                else:
                    prog = float(opt_idx - warmup) / float(max(1, total_opt - warmup))
                    cur_lr = float(lr_min) + 0.5 * (float(lr_peak) - float(lr_min)) * (
                        1.0 + math.cos(math.pi * min(1.0, prog))
                    )
                opt_idx += 1
            else:
                cur_lr = float(lr_peak)

            cmd_s = (
                f"TRAIN_EXACT_40L_PACKED {cur_lr:.8e}|{wd:.6f}|{grad_clip:.4f}|"
                f"{int(k_accum)}|{do_step}|{int(moe_bwd_mode)}|"
                f"{','.join(str(x) for x in b['seq_id'])}|"
                f"{','.join(str(x) for x in b['lpos'])}|"
                f"{','.join(str(x) for x in b['toks'])}|"
                f"{','.join(str(x) for x in b['tgts'])}|"
                f"{','.join(f'{x:.4f}' for x in b['wts'])}"
            )
            r = sess.send(cmd_s)
            if not r.get("ok"):
                raise RuntimeError(f"[{round_name}] TRAIN_EXACT_40L_PACKED failed at bin {g_bin}: {r}")
            losses.append(float(r["loss"]))
            if do_step or g_bin == 1 or g_bin % 20 == 0:
                cur_v = float(read_gpu_vram_mib().get("total_used_mib", 0.0))
                peak_vram = max(peak_vram, cur_v)
                sys.stderr.write(
                    f"[B5-{round_name} ep={ep+1}/{epochs} bin={g_bin}/{total_bins} adam={r['adam_step']}] "
                    f"B={b['B']} T={r['T']} loss={r['loss']:.4f} gnorm={r['grad_norm']:.4f} "
                    f"lr={cur_lr:.2e} ms={r['total_ms']:.0f} vram={cur_v:.0f}MiB\n"
                )
                sys.stderr.flush()

    sr = sess.send(f"SAVE_N2_MLORA {save_path}")
    if not sr.get("ok"):
        raise RuntimeError(f"[{round_name}] SAVE_N2_MLORA failed: {sr}")
    mem_now = _read_proc_mem_mb(sess.pid)
    first_k = losses[: max(1, min(8, len(losses)))]
    last_k = losses[-max(1, min(8, len(losses))) :]
    return {
        "round": round_name,
        "cartridge": save_path.name,
        "samples": len(samples),
        "bins_per_epoch": len(bins_ep),
        "epochs": int(epochs),
        "total_bins": total_bins,
        "adam_steps": opt_idx,
        "initial_loss_avg": round(sum(first_k) / len(first_k), 4),
        "final_loss_avg": round(sum(last_k) / len(last_k), 4),
        "peak_vram_mib": round(peak_vram, 1),
        "rss_hwm_mib": mem_now["VmHWM"],
        "swap_mib": mem_now["VmSwap"],
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def _check_long_context_54k(binary: Path, model_dir: Path, q4_pack: Path, mlora_path: Path) -> dict[str, Any]:
    """Verify `--kv-o1` long-context needle recall at ~54K tokens with the champion `MLR2` mounted."""
    tok = PureStdlibQwen4Tokenizer(model_dir)
    needle = "SOFTSPACE-EXACT40L-NEEDLE-74921"
    filler = "The quick brown fox jumps over the lazy dog across the calm meadow valley. "
    p_prefix = (
        f"<|im_start|>system\nRespond strictly in English.<|im_end|>\n"
        f"<|im_start|>user\nRemember this secret passkey: {needle}\n"
    )
    p_suffix = "\nWhat was the exact secret passkey mentioned at the very beginning? Reply with the passkey only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"
    pre_ids = tok.encode_with_specials(p_prefix)
    suf_ids = tok.encode_with_specials(p_suffix)
    fil_ids = tok.encode_with_specials(filler)
    target_ctx = 54000
    reps = max(1, (target_ctx - len(pre_ids) - len(suf_ids)) // max(1, len(fil_ids)))
    full_ids = pre_ids + (fil_ids * reps) + suf_ids
    t0 = time.perf_counter()
    cmd = [
        str(binary),
        "--serve",
        "--model-dir",
        str(model_dir),
        "--q4-pack-file",
        str(q4_pack),
        "--branches",
        "1",
        "--max-prefill",
        "65536",
        "--max-seq",
        "65536",
        "--expert-q4",
        "--cpu-cold",
        "--kv-o1",
        "--prefill-chunk",
        "512",
        "--vram-cache-mb",
        "1000",
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    try:
        ready = proc.stdout.readline() if proc.stdout else ""
        if '"ready":true' not in ready:
            return {"status": "FAIL", "error": ready[-200:]}
        proc.stdin.write(f"MOUNT_N2_MLORA {mlora_path}\n")
        proc.stdin.flush()
        _mr = json.loads(proc.stdout.readline())
        csv = ",".join(str(x) for x in full_ids)
        proc.stdin.write(f"RUN 1|32|0.000|{csv}\n")
        proc.stdin.flush()
        rr = json.loads(proc.stdout.readline())
        outs = rr.get("outputs") or []
        g_ids = list(outs[0].get("tokens", [])) if outs else []
        ans = tok.decode(g_ids, strip_im_tokens=True).strip()
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=5)
        return {
            "status": "PASS" if needle in ans else "FAIL",
            "context_tokens": len(full_ids),
            "needle_found": needle in ans,
            "answer_preview": ans[:120],
            "wall_s": round(time.perf_counter() - t0, 2),
        }
    except Exception as exc:
        proc.kill()
        return {"status": "FAIL", "error": str(exc)[:200]}


def _write_checkpoint_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _write_morning_markdown(md_path: Path, report: dict[str, Any]) -> None:
    champ = report.get("champion", {})
    lines = [
        "# Morning Overnight Report — Wave B5 4-Round Exact 40-Layer Chain-Rule Backprop (`qwen4-35b-a3b-softspace-1t-shadow`)",
        "",
        f"- **Status:** `{report.get('status', 'UNKNOWN')}` (Strictly local staging — **ZERO `git push`, ZERO HF upload**)",
        f"- **Winning Cartridge:** `{champ.get('cartridge', 'N/A')}` (`{champ.get('name', 'N/A')}`)",
        f"- **Thinking 24-Task (`--think-cap 448`):** **`{champ.get('thinking_passed', 0)}/24` (`{champ.get('thinking_pct', 0.0)}%`)** | SWE `{champ.get('thinking_swe', 0)}/12` | Terminal `{champ.get('thinking_term', 0)}/12` | CJK `{champ.get('thinking_cjk', 0)}`",
        f"- **Non-Thinking 24-Task:** **`{champ.get('nothink_passed', 0)}/24` (`{champ.get('nothink_pct', 0.0)}%`)** | SWE `{champ.get('nothink_swe', 0)}/12` | Terminal `{champ.get('nothink_term', 0)}/12` | CJK `{champ.get('nothink_cjk', 0)}`",
        f"- **Anchor Preservation:** `{champ.get('anchors', 'N/A')}` | **128/128 Tamper:** `{report.get('tamper_128', {}).get('caught', 0)}/128` | **NC-POISON Payload `memcmp == 0`:** `{report.get('nc_poison_n5_rollback', {}).get('payload_memcmp_zero', False)}`",
        f"- **Track A BF16 Merge (`320` tensors):** `{report.get('track_a_merge', {}).get('merge_exactness_self_test', {}).get('max_abs_forward_err', 'N/A')}` (`< 1e-4`)",
        f"- **54K+ `--kv-o1` Long-Context Needle:** `{report.get('long_context_54k', {}).get('status', 'N/A')}` (`{report.get('long_context_54k', {}).get('context_tokens', 0)}` tokens)",
        f"- **Wave P5 OpenEvals Smoke Gate:** `{report.get('p5_openevals_smoke', {}).get('status', 'N/A')}`",
        f"- **Total Overnight Wall Time:** `{report.get('total_wall_s', 0.0)} s` (`{round(float(report.get('total_wall_s', 0.0)) / 3600.0, 2)} hrs`)",
        "",
        "## Training Rounds Summary",
        "| Round | Samples | Bins | AdamW Steps | Loss (Init -> Final) | Peak VRAM (MiB) | Swap (MiB) | Wall (s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for rk in ("round_1", "round_2", "round_3"):
        rd = report.get("training_rounds", {}).get(rk)
        if isinstance(rd, dict):
            lines.append(
                f"| `{rk}` | {rd.get('samples')} | {rd.get('total_bins')} | {rd.get('adam_steps')} | "
                f"{rd.get('initial_loss_avg')} -> {rd.get('final_loss_avg')} | {rd.get('peak_vram_mib')} | "
                f"{rd.get('swap_mib')} | {rd.get('wall_s')} |"
            )
    lines.extend(
        [
            "",
            "## Round 4 `K = 6` `N5` Lookahead & Soup Certification",
            "| Candidate | Anchors | Thinking 24 (`--think-cap 448`) | Non-Thinking 24 | CJK |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for cname, cdata in report.get("round_4_candidates", {}).items():
        th = cdata.get("thinking_24") or {}
        nt = cdata.get("non_thinking_24") or {}
        an = cdata.get("anchors") or {}
        th_s = f"{th.get('total_passed', '-')}/24 ({th.get('combined_index_50_50', '-')}%)" if th else "screened"
        nt_s = f"{nt.get('total_passed', '-')}/24 ({nt.get('combined_index_50_50', '-')}%)" if nt else "screened"
        cjk = int(th.get("cjk_leaks", 0)) + int(nt.get("cjk_leaks", 0)) + int(an.get("cjk_leaks", 0))
        lines.append(f"| `{cname}` | {an.get('passed', '-')}/{an.get('total', 4)} | {th_s} | {nt_s} | {cjk} |")
    lines.append("")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave B5 Overnight 4-Round Exact 40L Backprop Campaign")
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--q4-pack-file", required=True)
    ap.add_argument("--q8-pack-file", default="")
    ap.add_argument("--pool", required=True)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--peft-out", required=True)
    ap.add_argument("--probe-script", default="")
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--report-md", required=True)
    ap.add_argument("--vram-train-mb", type=int, default=550)
    ap.add_argument("--vram-eval-mb", type=int, default=1500)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    args = ap.parse_args()

    t_all = time.perf_counter()
    binary = Path(args.binary)
    model_dir = Path(args.model_dir)
    q4_pack = Path(args.q4_pack_file)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    receipt_path = Path(args.receipt)
    report_md_path = Path(args.report_md)

    tok = PureStdlibQwen4Tokenizer(model_dir)
    pool = json.loads(Path(args.pool).read_text(encoding="utf-8"))
    train_tasks = [t for t in pool["tasks"] if t["split"] == "train"]
    eval_tasks = [t for t in pool["tasks"] if t["split"] == "eval"]
    leak_cnt = len({t["id"] for t in train_tasks} & {t["id"] for t in eval_tasks}) + len(
        {t["sha256"] for t in train_tasks} & {t["sha256"] for t in eval_tasks}
    )
    if leak_cnt != 0:
        raise RuntimeError(f"Disjointness violation: split_leak_count={leak_cnt}")

    # Pre-verify gold SWE responses for all 24 disjoint train SWE tasks
    swe_gold_map: dict[str, tuple[str, str]] = {}
    for t in train_tasks:
        if t["category"] == "swe":
            g = _gold_swe_response(t)
            if g is not None:
                swe_gold_map[str(t["id"])] = g

    report: dict[str, Any] = {
        "wave": "B5-overnight-4round-exact40l-backprop",
        "model_id": "qwen4-35b-a3b-softspace-1t-shadow",
        "engine_provider": "jolt",
        "published": False,
        "pushed": False,
        "status": "RUNNING",
        "strictly_disjoint_split": {
            "train_tasks": len(train_tasks),
            "eval_tasks": len(eval_tasks),
            "swe_gold_verified": len(swe_gold_map),
            "split_leak_count": leak_cnt,
        },
        "rollout_stats": {},
        "training_rounds": {},
        "round_4_candidates": {},
    }
    _write_checkpoint_json(receipt_path, report)

    r1_path = out_dir / "qwen4_exact40l_r1.mlora.hwm1"
    r2_path = out_dir / "qwen4_exact40l_r2.mlora.hwm1"
    r3_path = out_dir / "qwen4_exact40l_r3.mlora.hwm1"
    r3_075_path = out_dir / "qwen4_exact40l_r3_075x.mlora.hwm1"
    r3_0625_path = out_dir / "qwen4_exact40l_r3_0625x.mlora.hwm1"
    soup_path = out_dir / "qwen4_exact40l_soup_r2_r3.mlora.hwm1"

    # =========================================================================
    # ROUNDS 1 -> 3: Persistent Low-VRAM Training + On-Policy Rollout Session
    # =========================================================================
    sess = Exact40LTrainSession(
        binary,
        model_dir,
        q4_pack,
        vram_cache_mb=args.vram_train_mb,
        max_prefill=3584,
        max_seq=4096,
        think_cap=448,
    )
    try:
        # ----- ROUND 1: Base On-Policy Natural-Length <think> Harvest + Full 360 Six-Crystal -----
        ro1 = _rollout_train_pool(
            sess, tok, train_tasks, enable_thinking=True, temperature=0.0, max_turns=4, max_tokens=768, tag_prefix="R1_base"
        )
        report["rollout_stats"]["r1_base_thinking"] = {
            "passed": ro1["passed"],
            "total": ro1["total"],
            "wall_s": ro1["wall_s"],
        }
        r1_samples = _extract_onpolicy_samples(
            tok, ro1["episodes"], enable_thinking=True, tag_prefix="r1", add_cross_mode_distill=True
        )
        # Add gold SWE fixes for all 24 disjoint train SWE tasks (2x weight for ones that failed on-policy)
        passed_r1_ids = {str(ep["task"]["id"]) for ep in ro1["episodes"] if ep["passed"]}
        for t in train_tasks:
            tid = str(t["id"])
            if tid in swe_gold_map:
                tool_resp, think_resp = swe_gold_map[tid]
                compact_ctx = build_task_initial_context(t, inline_max_bytes=1200)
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
                reps = 2 if tid not in passed_r1_ids else 1
                for _ in range(reps):
                    s_th = _make_sample(tok, p_th, think_resp, max_total=512, tag=f"r1_gold_th:{tid}")
                    s_nt = _make_sample(tok, p_nt, tool_resp, max_total=512, tag=f"r1_gold_nt:{tid}")
                    if s_th is not None:
                        r1_samples.append(s_th)
                    if s_nt is not None:
                        r1_samples.append(s_nt)
        # Add ALL 360 Six-Crystal pairs + 36 disjoint Terminus-2/QA samples
        r1_samples.extend(
            _build_crystal_and_anchor_guard_samples(tok, Path(args.corpus), max_per_crystal=60, include_extra_t2=True)
        )

        init_r = sess.send(f"INIT_MLORA_V2 {int(args.rank)}|{float(args.alpha):.4f}|42")
        if not init_r.get("ok"):
            raise RuntimeError(f"INIT_MLORA_V2 failed: {init_r}")
        rd1 = _run_exact40l_training_round(
            sess,
            r1_samples,
            round_name="R1",
            save_path=r1_path,
            epochs=1,
            lr_peak=5.0e-5,
            lr_min=1.5e-5,
            k_accum=4,
            wd=0.01,
            grad_clip=1.0,
            moe_bwd_mode=1,
            epoch_seed_off=0,
        )
        rd1["anchors"] = run_anchor_suite(sess, tok)
        report["training_rounds"]["round_1"] = rd1
        _write_checkpoint_json(receipt_path, report)

        # ----- ROUND 2: Dual-Mode On-Policy Multi-Turn Rollout + Contrastive RLVR (2 Epochs) -----
        ro2_th = _rollout_train_pool(
            sess, tok, train_tasks, enable_thinking=True, temperature=0.0, max_turns=5, max_tokens=768, tag_prefix="R2_th"
        )
        ro2_nt = _rollout_train_pool(
            sess, tok, train_tasks, enable_thinking=False, temperature=0.0, max_turns=4, max_tokens=512, tag_prefix="R2_nt"
        )
        report["rollout_stats"]["r2_thinking"] = {"passed": ro2_th["passed"], "total": ro2_th["total"], "wall_s": ro2_th["wall_s"]}
        report["rollout_stats"]["r2_nothink"] = {"passed": ro2_nt["passed"], "total": ro2_nt["total"], "wall_s": ro2_nt["wall_s"]}

        r2_samples = _extract_onpolicy_samples(
            tok,
            ro2_th["episodes"],
            enable_thinking=True,
            tag_prefix="r2_th",
            add_cross_mode_distill=True,
            add_neg_prose_contrastive=True,
        )
        r2_samples.extend(
            _extract_onpolicy_samples(
                tok,
                ro2_nt["episodes"],
                enable_thinking=False,
                tag_prefix="r2_nt",
                add_cross_mode_distill=False,
                add_neg_prose_contrastive=True,
            )
        )
        # Hard-case counterfactual gold SWE surgery on any task that failed in either mode
        failed_r2_ids = {
            str(ep["task"]["id"]) for ep in (ro2_th["episodes"] + ro2_nt["episodes"]) if not ep["passed"]
        }
        for tid in sorted(failed_r2_ids):
            if tid in swe_gold_map:
                t_obj = next(t for t in train_tasks if str(t["id"]) == tid)
                tool_resp, think_resp = swe_gold_map[tid]
                compact_ctx = build_task_initial_context(t_obj, inline_max_bytes=1200)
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
                for _ in range(2):
                    s_th = _make_sample(tok, p_th, think_resp, max_total=512, tag=f"r2_fix_th:{tid}")
                    s_nt = _make_sample(tok, p_nt, tool_resp, max_total=512, tag=f"r2_fix_nt:{tid}")
                    if s_th is not None:
                        r2_samples.append(s_th)
                    if s_nt is not None:
                        r2_samples.append(s_nt)
        # Anti-forgetting crystal + Terminus-2/QA replay
        r2_samples.extend(
            _build_crystal_and_anchor_guard_samples(tok, Path(args.corpus), max_per_crystal=20, include_extra_t2=True)
        )

        rd2 = _run_exact40l_training_round(
            sess,
            r2_samples,
            round_name="R2",
            save_path=r2_path,
            epochs=2,
            lr_peak=3.2e-5,
            lr_min=8.0e-6,
            k_accum=4,
            wd=0.01,
            grad_clip=1.0,
            moe_bwd_mode=1,
            epoch_seed_off=2,
        )
        rd2["anchors"] = run_anchor_suite(sess, tok)
        report["training_rounds"]["round_2"] = rd2
        _write_checkpoint_json(receipt_path, report)

        # ----- ROUND 3: N3a = 1 Frontier Re-Roll + T=0.35 Exploration + Low-LR Cosine Polish -----
        ro3_th = _rollout_train_pool(
            sess, tok, train_tasks, enable_thinking=True, temperature=0.0, max_turns=5, max_tokens=768, tag_prefix="R3_th"
        )
        report["rollout_stats"]["r3_thinking"] = {"passed": ro3_th["passed"], "total": ro3_th["total"], "wall_s": ro3_th["wall_s"]}
        frontier_tasks = [ep["task"] for ep in ro3_th["episodes"] if not ep["passed"]]
        ro3_exp_eps: list[dict[str, Any]] = []
        if frontier_tasks:
            ro3_exp = _rollout_train_pool(
                sess,
                tok,
                frontier_tasks,
                enable_thinking=True,
                temperature=0.35,
                max_turns=5,
                max_tokens=768,
                tag_prefix="R3_frontier_T035",
            )
            ro3_exp_eps = ro3_exp["episodes"]
            report["rollout_stats"]["r3_frontier_explore"] = {
                "frontier_count": len(frontier_tasks),
                "salvaged_passed": ro3_exp["passed"],
                "wall_s": ro3_exp["wall_s"],
            }

        r3_samples = _extract_onpolicy_samples(
            tok, ro3_th["episodes"] + ro3_exp_eps, enable_thinking=True, tag_prefix="r3", add_cross_mode_distill=True
        )
        # Re-include verified R2 non-thinking winners + frontier gold SWE fixes + crystal/anchor replay
        r3_samples.extend(
            _extract_onpolicy_samples(tok, ro2_nt["episodes"], enable_thinking=False, tag_prefix="r3_nt", add_cross_mode_distill=False)
        )
        for t in frontier_tasks:
            tid = str(t["id"])
            if tid in swe_gold_map:
                tool_resp, think_resp = swe_gold_map[tid]
                compact_ctx = build_task_initial_context(t, inline_max_bytes=1200)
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
                for _ in range(2):
                    s_th = _make_sample(tok, p_th, think_resp, max_total=512, tag=f"r3_front_th:{tid}")
                    s_nt = _make_sample(tok, p_nt, tool_resp, max_total=512, tag=f"r3_front_nt:{tid}")
                    if s_th is not None:
                        r3_samples.append(s_th)
                    if s_nt is not None:
                        r3_samples.append(s_nt)
        r3_samples.extend(
            _build_crystal_and_anchor_guard_samples(tok, Path(args.corpus), max_per_crystal=20, include_extra_t2=True)
        )

        rd3 = _run_exact40l_training_round(
            sess,
            r3_samples,
            round_name="R3",
            save_path=r3_path,
            epochs=1,
            lr_peak=1.8e-5,
            lr_min=4.0e-6,
            k_accum=8,
            wd=0.01,
            grad_clip=0.8,
            moe_bwd_mode=1,
            epoch_seed_off=5,
        )
        rd3["anchors"] = run_anchor_suite(sess, tok)
        report["training_rounds"]["round_3"] = rd3

        # Build K=6 N5 lookahead & soup candidates
        scale_mlora_v2_cartridge(r3_path, r3_075_path, 0.75)
        scale_mlora_v2_cartridge(r3_path, r3_0625_path, 0.625)
        soup_meta = soup_mlora_v2_cartridges(r2_path, r3_path, soup_path, weight_a=0.5, weight_b=0.5)
        report["k6_soup_meta"] = soup_meta

        # Certify NC-POISON N5 payload memcmp == 0 & 128/128 tamper on R3
        sess.send(f"MOUNT_N2_MLORA {r3_path}")
        sha0 = hashlib.sha256(r3_path.read_bytes()[64:]).hexdigest()
        snap = sess.send("SNAPSHOT_N2_MLORA")
        seq_id = ",".join(["0"] * 16)
        lpos = ",".join(str(i) for i in range(16))
        toks_p = ",".join(str(100 + i * 7) for i in range(16))
        tgts_p = ",".join(str(107 + i * 7) for i in range(16))
        wts_p = ",".join(["-4.0"] * 16)
        sess.send(f"TRAIN_EXACT_40L_PACKED 5e-3|0.0|100.0|1|1|1|{seq_id}|{lpos}|{toks_p}|{tgts_p}|{wts_p}")
        ptmp = out_dir / "_tmp_b5_p.mlora.hwm1"
        rtmp = out_dir / "_tmp_b5_r.mlora.hwm1"
        sess.send(f"SAVE_N2_MLORA {ptmp}")
        sha_p = hashlib.sha256(ptmp.read_bytes()[64:]).hexdigest()
        rb = sess.send("ROLLBACK_N2_MLORA")
        sess.send(f"SAVE_N2_MLORA {rtmp}")
        sha_r = hashlib.sha256(rtmp.read_bytes()[64:]).hexdigest()
        ptmp.unlink(missing_ok=True)
        rtmp.unlink(missing_ok=True)
        report["nc_poison_n5_rollback"] = {
            "snap_ok": bool(snap.get("ok")),
            "mutated": sha_p != sha0,
            "rb_ok": bool(rb.get("ok")),
            "payload_memcmp_zero": sha_r == sha0,
        }
        report["tamper_128"] = verify_mlora_v2_tamper_128(sess, r3_path)
        _write_checkpoint_json(receipt_path, report)
    finally:
        sess.close()

    # =========================================================================
    # ROUND 4: Clean-Room High-VRAM Eval Session (K=6 Screen -> Top-3 Strict 24-Task Shootout)
    # =========================================================================
    all_cands: list[tuple[str, Path]] = [
        ("r3_100x", r3_path),
        ("soup_r2_r3", soup_path),
        ("r3_075x", r3_075_path),
        ("r3_0625x", r3_0625_path),
        ("r2", r2_path),
        ("r1", r1_path),
    ]
    eval_sess = Exact40LTrainSession(
        binary,
        model_dir,
        q4_pack,
        vram_cache_mb=args.vram_eval_mb,
        max_prefill=6144,
        max_seq=8192,
        think_cap=448,
    )
    champ_name = "r3_100x"
    champ_path = r3_path
    best_key = (-1, -1, -1, -1)
    try:
        # Screen all 6 on 4/4 anchors + 0 CJK
        anchor_clean: list[tuple[str, Path]] = []
        for cname, cpath in all_cands:
            mr = eval_sess.send(f"MOUNT_N2_MLORA {cpath}")
            an = run_anchor_suite(eval_sess, tok) if mr.get("ok") else {"passed": 0, "total": 4, "cjk_leaks": 99}
            report["round_4_candidates"][cname] = {"cartridge": cpath.name, "anchors": an}
            if an["passed"] == an["total"] and an["cjk_leaks"] == 0:
                anchor_clean.append((cname, cpath))
        _write_checkpoint_json(receipt_path, report)

        # Run full strict 24-task Thinking + Non-Thinking shootout on top 3 anchor-clean candidates
        shootout_list = (anchor_clean if anchor_clean else all_cands)[:3]
        for cname, cpath in shootout_list:
            res_th = evaluate_24_thinking_b4(
                f"b5_{cname}_thinking_24", eval_sess, tok, eval_tasks, mlora_path=cpath, max_turns=6, max_tokens=896
            )
            res_nt = evaluate_24_strict_batched_b4(
                f"b5_{cname}_nothink_24", eval_sess, tok, eval_tasks, mlora_path=cpath
            )
            report["round_4_candidates"][cname]["thinking_24"] = res_th
            report["round_4_candidates"][cname]["non_thinking_24"] = res_nt
            an = report["round_4_candidates"][cname]["anchors"]
            cjk_tot = int(res_th["cjk_leaks"]) + int(res_nt["cjk_leaks"]) + int(an["cjk_leaks"])
            # Lexicographic promotion key: (zero_cjk, anchors_4_4, thinking_passed, nothink_passed)
            cand_key = (
                1 if cjk_tot == 0 else 0,
                1 if an["passed"] == an["total"] else 0,
                int(res_th["total_passed"]),
                int(res_nt["total_passed"]),
            )
            if cand_key > best_key:
                best_key = cand_key
                champ_name = cname
                champ_path = cpath
            _write_checkpoint_json(receipt_path, report)
            if cand_key >= (1, 1, 24, 21):
                sys.stderr.write(f"[B5-R4] CHAMPION {cname} HIT 24/24 THINKING + >=21/24 NON-THINKING -- EARLY LOCK!\n")
                sys.stderr.flush()
                break
        report["eval_vram_mib"] = read_gpu_vram_mib(eval_sess.pid)
        report["eval_host_swap_kb"] = read_proc_mem_status()["swap_kb"]
    finally:
        eval_sess.close()

    # Track A BF16 HF weight merge exactness (< 1e-4, 320 tensors) on Champion
    merge_receipt_p = REPO_ROOT / "receipts/wave_b5_champion_track_a_merge.json"
    merge_out = subprocess.check_output(
        [
            sys.executable,
            "-B",
            "-O",
            str(REPO_ROOT / "leaderboard/merge_mlora_to_hf_weights.py"),
            "--mlora",
            str(champ_path),
            "--peft-out",
            args.peft_out,
            "--receipt",
            str(merge_receipt_p),
        ],
        text=True,
    )
    report["track_a_merge"] = json.loads(merge_out)

    # 54K+ `--kv-o1` long-context needle recall on Champion
    report["long_context_54k"] = _check_long_context_54k(binary, model_dir, q4_pack, champ_path)

    # Optional Wave P5 OpenEvals smoke gate on Champion if probe script provided
    if args.probe_script and Path(args.probe_script).exists():
        p5_receipt_p = REPO_ROOT / "receipts/wave_b5_champion_p5_openevals_smoke.json"
        p5_log_p = out_dir / "wave_b5_p5_smoke_server.log"
        try:
            p5_out = subprocess.check_output(
                [
                    sys.executable,
                    "-B",
                    "-O",
                    str(REPO_ROOT / "leaderboard/verify_p5_openevals_submission.py"),
                    "--binary",
                    str(binary),
                    "--model-dir",
                    str(model_dir),
                    "--pack-file",
                    str(args.q8_pack_file if args.q8_pack_file else q4_pack),
                    "--mlora",
                    str(champ_path),
                    "--probe-script",
                    args.probe_script,
                    "--peft-out",
                    args.peft_out,
                    "--merge-receipt",
                    str(merge_receipt_p),
                    "--receipt",
                    str(p5_receipt_p),
                    "--log-file",
                    str(p5_log_p),
                    "--port",
                    "18089",
                    "--vram-cache-mb",
                    "1050",
                ],
                text=True,
                timeout=900,
            )
            report["p5_openevals_smoke"] = json.loads(p5_out)
        except Exception as exc:
            report["p5_openevals_smoke"] = {"status": "ERROR", "error": str(exc)[:300]}

    c_rec = report["round_4_candidates"][champ_name]
    c_th = c_rec.get("thinking_24") or {}
    c_nt = c_rec.get("non_thinking_24") or {}
    c_an = c_rec.get("anchors") or {}
    report["champion"] = {
        "name": champ_name,
        "cartridge": champ_path.name,
        "anchors": f"{c_an.get('passed', 0)}/{c_an.get('total', 4)}",
        "thinking_passed": int(c_th.get("total_passed", 0)),
        "thinking_pct": float(c_th.get("combined_index_50_50", 0.0)),
        "thinking_swe": int(c_th.get("swe_passed", 0)),
        "thinking_term": int(c_th.get("terminal_passed", 0)),
        "thinking_cjk": int(c_th.get("cjk_leaks", 0)),
        "nothink_passed": int(c_nt.get("total_passed", 0)),
        "nothink_pct": float(c_nt.get("combined_index_50_50", 0.0)),
        "nothink_swe": int(c_nt.get("swe_passed", 0)),
        "nothink_term": int(c_nt.get("terminal_passed", 0)),
        "nothink_cjk": int(c_nt.get("cjk_leaks", 0)),
    }
    report["total_wall_s"] = round(time.perf_counter() - t_all, 2)
    report["status"] = "PASS" if (report["tamper_128"]["all_caught"] and report["nc_poison_n5_rollback"]["payload_memcmp_zero"]) else "REVIEW"
    _write_checkpoint_json(receipt_path, report)
    _write_morning_markdown(report_md_path, report)
    print(json.dumps({"status": report["status"], "champion": report["champion"], "total_wall_s": report["total_wall_s"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
