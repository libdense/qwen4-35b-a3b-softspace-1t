#!/usr/bin/env python3
"""Wave P4-OnPolicy-RLVR-QSpeed - True On-Policy Contrastive GRPO on Upgraded Q2 Engine +
Full 24-Task Strictly Held-Out OpenEvals Promotion Shootout (`qwen4-35b-a3b-softspace-1t-shadow`).

Key upgrades over the off-policy P4-Full360 bake:
  1. Uses the Wave Q2 speed-upgraded `qwen4_swarm_cuda` engine (`--expert-q4 --cpu-cold
     --vram-cache-mb 2200 --branches 4 --kv-q8`, grouped `__dp4a()` + per-layer CUDA Graphs +
     4-row row-sharded AVX2 -> +49-54% lossless B=1 and 50+ tok/s B=4!).
  2. Trains TRUE ON-POLICY across all 48 strictly disjoint `train` tasks (24 multi-language SWE
     + 24 Linux Terminal, ZERO overlap with the 24 held-out `eval` tasks) under the exact live
     `AGENT_SYSTEM_PROMPT` + `PI_AGENT_TOOLS` prompt schema.
  3. Targets the exact observed #1 failure mode (`turns_used == 1, total_tool_calls == 0`
     premature prose exits) via contrastive GRPO (`adv < 0` on own failed Turn-1 prose,
     `adv > 0` on sandbox-verified counterfactual gold `<tool_call>` or `B=4` `T=0.40`
     on-policy winner rollouts) + concise Terminus-2 JSON anchor steps.
  4. Applies `N3a` frontier curriculum skipping in Round 2 (re-rolls ONLY Round-1 failed train
     tasks), `K=4` `N5` speculative delta-blend selection, `O(log W)` `NC-POISON` WAL bisection,
     128/128 `HWM1` tamper verification, and full 24-task held-out strict 1-shot A/B certification.

Zero PyTorch, zero assert statements (safe under `python3 -B -O`),
zero hardcoded host paths, clean under `SoftspaceOracle v6 --strict-zero-lut`.
"""

from __future__ import annotations

import argparse
import json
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
from eval_leaderboard_local_ab import wilson_ci95  # noqa: E402
from qwen4_openai_harbor_server import (  # noqa: E402
    PureStdlibQwen4Tokenizer,
    count_cjk_chars,
    format_qwen4_chat_prompt,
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
from train_p4_full360_shadow_n4 import evaluate_24_strict_batched_b4, run_wal_poison_nc_n4  # noqa: E402
from train_p4_six_crystal_sc049_bake import (  # noqa: E402
    run_anchor_suite,
    verify_tamper_128,
)
from train_qwen4_leaderboard_rlvr import write_mlora_cartridge  # noqa: E402


class FastQ2ShadowSession:
    """Persistent Wave-Q2 speed-upgraded `qwen4_swarm_cuda --serve --cpu-cold` session."""

    def __init__(self, binary: Path, model_dir: Path, pack_file: Path, vram_cache_mb: int = 2200) -> None:
        cmd = [
            str(binary),
            "--serve",
            "--model-dir",
            str(model_dir),
            "--pack-file",
            str(pack_file),
            "--branches",
            "4",
            "--max-prefill",
            "3584",
            "--max-seq",
            "4608",
            "--expert-q4",
            "--cpu-cold",
            "--kv-q8",
            "--prefill-chunk",
            "512",
            "--vram-cache-mb",
            str(int(vram_cache_mb)),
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

    def send(self, line: str) -> dict[str, Any]:
        if self.proc.stdin is None or self.proc.stdout is None:
            raise RuntimeError("pipes closed")
        self.proc.stdin.write(line.rstrip("\n") + "\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline()
        if not resp:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"EOF: {err[-400:]}")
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


def blend_mlora_cartridges(base_path: Path, trained_path: Path, dst_path: Path, delta_mult: float) -> dict[str, Any]:
    """Create K=4 N5 lookahead candidate: W_blend = W_base + delta_mult * (W_trained - W_base)."""
    b0 = base_path.read_bytes()
    b1 = trained_path.read_bytes()
    _mg, _tg, _v, layers, dim, rank, sites, scale = struct.unpack_from("<4s4sIIIIIf", b1, 0)
    alpha = float(scale) * float(rank)
    a0 = np.frombuffer(b0[64:], dtype=np.float16).astype(np.float32)
    a1 = np.frombuffer(b1[64:], dtype=np.float16).astype(np.float32)
    blended = (a0 + float(delta_mult) * (a1 - a0)).astype(np.float16)
    return write_mlora_cartridge(dst_path, blended, layers=layers, dim=dim, rank=rank, sites=sites, alpha=alpha)


def _trim_prompt_ids(ids: list[int], max_len: int = 3300) -> list[int]:
    if len(ids) <= max_len:
        return ids
    head = min(768, max_len // 4)
    return ids[:head] + ids[-(max_len - head) :]


def _build_gold_swe_turn1_response(task: dict[str, Any]) -> str | None:
    """Build exact Pi-tool `<tool_call>` JSON response from a train SWE task's `gold_files`."""
    gfiles = task.get("gold_files") or {}
    if not isinstance(gfiles, dict) or not gfiles:
        return None
    parts: list[str] = []
    for rel_path, content in gfiles.items():
        call_obj = {"name": "write_file", "arguments": {"path": str(rel_path), "content": str(content)}}
        parts.append(f"<tool_call>\n{json.dumps(call_obj)}\n</tool_call>")
    vcmd = str(task.get("verify_cmd", "")).strip()
    if vcmd:
        vobj = {"name": "bash", "arguments": {"command": vcmd}}
        parts.append(f"<tool_call>\n{json.dumps(vobj)}\n</tool_call>")
    return "\n".join(parts)


def _verify_candidate_response_in_sandbox(task: dict[str, Any], raw_text: str) -> bool:
    """Verify a synthesized or sampled Turn-1 tool response actually passes `run_verify`."""
    calls = parse_tool_calls(raw_text)
    if not calls:
        return False
    with tempfile.TemporaryDirectory(prefix="rlvr_vgold_") as td:
        ws = Path(td)
        materialize_task(task, ws)
        for c in calls[:4]:
            fname = str(c.get("name", ""))
            fargs = c.get("arguments", {})
            execute_sandbox_tool(ws, fname, fargs if isinstance(fargs, dict) else {})
        ok_v, _msg = run_verify(task, ws)
        return bool(ok_v)


def rollout_tasks_onpolicy_b4(
    sess: FastQ2ShadowSession,
    tok: PureStdlibQwen4Tokenizer,
    tasks: list[dict[str, Any]],
    *,
    tag: str,
    max_turns: int = 5,
    max_tokens: int = 384,
) -> dict[str, Any]:
    """Execute on-policy multi-turn B=4 rollouts capturing Turn-1 prompt/response IDs & grades."""
    t0 = time.perf_counter()
    episodes: list[dict[str, Any]] = []
    total_gen_tokens = 0
    total_decode_s = 0.0

    for g_start in range(0, len(tasks), 4):
        group = tasks[g_start : g_start + 4]
        states: list[dict[str, Any]] = []
        tmp_dirs: list[tempfile.TemporaryDirectory[str]] = []
        try:
            for t in group:
                tid_str = str(t.get("id") or t.get("task_id") or "task")
                td = tempfile.TemporaryDirectory(prefix=f"rlvr_tr_{tid_str}_")
                tmp_dirs.append(td)
                ws = Path(td.name)
                materialize_task(t, ws)
                init_ctx = build_task_initial_context(t)
                msgs = [
                    {"role": "system", "content": AGENT_SYSTEM_PROMPT},
                    {"role": "user", "content": init_ctx},
                ]
                states.append(
                    {
                        "task": t,
                        "tid": tid_str,
                        "ws": ws,
                        "messages": msgs,
                        "done": False,
                        "turns": 0,
                        "calls": 0,
                        "valid_calls": 0,
                        "cjk": 0,
                        "turn1_prompt_ids": [],
                        "turn1_gen_ids": [],
                        "turn1_text": "",
                    }
                )

            for turn_idx in range(max_turns):
                active = [st for st in states if not st["done"]]
                if not active:
                    break
                csvs: list[str] = []
                active_pids: list[list[int]] = []
                for st in active:
                    p_str = format_qwen4_chat_prompt(
                        st["messages"], PI_AGENT_TOOLS, enable_thinking=False, preserve_thinking=False
                    )
                    ids = _trim_prompt_ids(tok.encode_with_specials(p_str), 3300)
                    active_pids.append(ids)
                    csvs.append(",".join(str(x) for x in ids))

                if len(active) >= 2:
                    resp = sess.send(f"RUN_MULTI_TASK {len(active)}|{max_tokens}|0.000|{';'.join(csvs)}")
                else:
                    resp = sess.send(f"RUN 1|{max_tokens}|0.000|{csvs[0]}")
                total_decode_s += max(float(resp.get("decode_s", 0.01)), 1e-6)
                outs = resp.get("outputs") or []

                for idx, st in enumerate(active):
                    g_ids = list(outs[idx].get("tokens", [])) if idx < len(outs) else []
                    total_gen_tokens += len(g_ids)
                    raw_text = tok.decode(g_ids, strip_im_tokens=True)
                    if turn_idx == 0:
                        st["turn1_prompt_ids"] = active_pids[idx]
                        st["turn1_gen_ids"] = g_ids
                        st["turn1_text"] = raw_text
                    st["turns"] += 1
                    st["cjk"] += count_cjk_chars(raw_text)
                    calls = parse_tool_calls(raw_text)
                    if not calls:
                        st["messages"].append({"role": "assistant", "content": raw_text})
                        st["done"] = True
                        continue
                    st["messages"].append({"role": "assistant", "content": raw_text})
                    tool_outputs: list[str] = []
                    for c in calls[:4]:
                        st["calls"] += 1
                        fname = str(c.get("name", ""))
                        fargs = c.get("arguments", {})
                        ok_exec, out_txt = execute_sandbox_tool(
                            st["ws"], fname, fargs if isinstance(fargs, dict) else {}
                        )
                        if ok_exec:
                            st["valid_calls"] += 1
                        tool_outputs.append(f"[{fname}] {out_txt}")
                    st["messages"].append({"role": "tool", "content": "\n\n".join(tool_outputs)})

            for st in states:
                ok_v, msg_v = run_verify(st["task"], st["ws"])
                ep = {
                    "task": st["task"],
                    "task_id": st["tid"],
                    "category": st["task"]["category"],
                    "language": st["task"].get("language", "bash"),
                    "passed": bool(ok_v),
                    "turns_used": st["turns"],
                    "total_tool_calls": st["calls"],
                    "valid_tool_calls": st["valid_calls"],
                    "cjk_leaks": st["cjk"],
                    "turn1_prompt_ids": st["turn1_prompt_ids"],
                    "turn1_gen_ids": st["turn1_gen_ids"],
                    "turn1_text": st["turn1_text"],
                    "verify_msg": str(msg_v)[:120],
                }
                episodes.append(ep)
                sys.stderr.write(
                    f"[{tag}] {len(episodes)}/{len(tasks)} {st['tid']} "
                    f"pass={ok_v} turns={st['turns']} calls={st['calls']} cjk={st['cjk']}\n"
                )
                sys.stderr.flush()
        finally:
            for td in tmp_dirs:
                td.cleanup()

    wall_s = time.perf_counter() - t0
    n_pass = sum(1 for e in episodes if e["passed"])
    n_zero_call = sum(1 for e in episodes if (not e["passed"]) and e["total_tool_calls"] == 0)
    return {
        "episodes": episodes,
        "passed": n_pass,
        "total": len(episodes),
        "pass_pct": round(100.0 * n_pass / max(1, len(episodes)), 2),
        "zero_call_failures": n_zero_call,
        "total_gen_tokens": total_gen_tokens,
        "agg_decode_tok_s": round(total_gen_tokens / max(total_decode_s, 1e-6), 2),
        "wall_s": round(wall_s, 2),
    }


def sample_onpolicy_winner_b4(
    sess: FastQ2ShadowSession,
    tok: PureStdlibQwen4Tokenizer,
    task: dict[str, Any],
    prompt_ids: list[int],
    *,
    max_turns: int = 4,
    max_tokens: int = 384,
) -> list[int] | None:
    """Run B=4 diverse temperature=0.40 on-policy counterfactual rollouts for a failed terminal task."""
    csv = ",".join(str(x) for x in prompt_ids)
    resp = sess.send(f"RUN_MULTI_TASK 4|{max_tokens}|0.400|{csv};{csv};{csv};{csv}")
    outs = resp.get("outputs") or []
    init_ctx = build_task_initial_context(task)

    for b_idx in range(min(4, len(outs))):
        g_ids = list(outs[b_idx].get("tokens", []))
        if not g_ids:
            continue
        raw_t1 = tok.decode(g_ids, strip_im_tokens=True)
        if count_cjk_chars(raw_t1) > 0:
            continue
        calls = parse_tool_calls(raw_t1)
        if not calls:
            continue
        with tempfile.TemporaryDirectory(prefix="rlvr_cf4_") as td:
            ws = Path(td)
            materialize_task(task, ws)
            msgs = [
                {"role": "system", "content": AGENT_SYSTEM_PROMPT},
                {"role": "user", "content": init_ctx},
                {"role": "assistant", "content": raw_t1},
            ]
            t_outs: list[str] = []
            for c in calls[:4]:
                fname = str(c.get("name", ""))
                fargs = c.get("arguments", {})
                _ok, txt = execute_sandbox_tool(ws, fname, fargs if isinstance(fargs, dict) else {})
                t_outs.append(f"[{fname}] {txt}")
            msgs.append({"role": "tool", "content": "\n\n".join(t_outs)})
            ok_now, _ = run_verify(task, ws)
            if ok_now:
                return g_ids
            for _t in range(1, max_turns):
                p_str = format_qwen4_chat_prompt(msgs, PI_AGENT_TOOLS, enable_thinking=False, preserve_thinking=False)
                ids = _trim_prompt_ids(tok.encode_with_specials(p_str), 3300)
                r2 = sess.send(f"RUN 1|{max_tokens}|0.000|{','.join(str(x) for x in ids)}")
                g2 = list((r2.get("outputs") or [{}])[0].get("tokens", []))
                txt2 = tok.decode(g2, strip_im_tokens=True)
                if count_cjk_chars(txt2) > 0:
                    break
                c2 = parse_tool_calls(txt2)
                msgs.append({"role": "assistant", "content": txt2})
                if not c2:
                    break
                to2: list[str] = []
                for c in c2[:4]:
                    fname = str(c.get("name", ""))
                    fargs = c.get("arguments", {})
                    _ok, txt = execute_sandbox_tool(ws, fname, fargs if isinstance(fargs, dict) else {})
                    to2.append(f"[{fname}] {txt}")
                msgs.append({"role": "tool", "content": "\n\n".join(to2)})
                ok_now, _ = run_verify(task, ws)
                if ok_now:
                    return g_ids
    return None


def _run_grpo_step(
    sess: FastQ2ShadowSession,
    p_ids: list[int],
    r_ids: list[int],
    *,
    lr: float,
    adv: float,
    do_eval: int = 0,
    max_prompt_toks: int = 1024,
    max_resp_toks: int = 64,
) -> dict[str, Any]:
    p_trim = p_ids[-max_prompt_toks:] if len(p_ids) > max_prompt_toks else list(p_ids)
    r_trim = r_ids[:max_resp_toks]
    if len(p_trim) < 2 or len(r_trim) < 2:
        return {"ok": False, "skipped": True}
    seq_ids = p_trim + r_trim
    cmd = f"TRAIN_N2_GRPO_BATCH {lr:.6f}|0.200|{adv:.3f}|{len(p_trim)}|{do_eval}|{','.join(str(x) for x in seq_ids)}"
    return sess.send(cmd)


def apply_contrastive_grpo_round(
    sess: FastQ2ShadowSession,
    tok: PureStdlibQwen4Tokenizer,
    episodes: list[dict[str, Any]],
    *,
    round_num: int,
    lr_pos: float,
    lr_neg: float,
    reinforce_winners: bool = True,
) -> dict[str, Any]:
    """Run contrastive on-policy GRPO updates from graded episodes."""
    t0 = time.perf_counter()
    pos_steps = 0
    neg_steps = 0
    cf_gold_steps = 0
    cf_tree_wins = 0
    self_imitate_steps = 0
    total_grad_positions = 0
    probes: list[dict[str, Any]] = []

    for idx, ep in enumerate(episodes):
        p_ids = ep["turn1_prompt_ids"]
        g_ids = ep["turn1_gen_ids"]
        task = ep["task"]

        if ep["passed"] and ep["total_tool_calls"] >= 1 and ep["cjk_leaks"] == 0:
            if reinforce_winners and len(g_ids) >= 4:
                do_ev = 1 if (self_imitate_steps < 2) else 0
                r = _run_grpo_step(sess, p_ids, g_ids, lr=lr_pos * 0.5, adv=0.40, do_eval=do_ev)
                if r.get("ok"):
                    pos_steps += 1
                    self_imitate_steps += 1
                    total_grad_positions += int(r.get("positions", 0))
                    if do_ev:
                        probes.append(
                            {
                                "round": round_num,
                                "task_id": ep["task_id"],
                                "kind": "self_imitate_win",
                                "delta_logp": float(r.get("delta_logp", 0.0)),
                            }
                        )
            continue

        # Failed episode: contrastive negative push on own failed Turn-1 (stronger for calls==0 prose exits!)
        neg_adv = -0.45 if ep["total_tool_calls"] == 0 else -0.25
        if len(g_ids) >= 4:
            rn = _run_grpo_step(sess, p_ids, g_ids, lr=lr_neg, adv=neg_adv, do_eval=0, max_resp_toks=48)
            if rn.get("ok"):
                neg_steps += 1
                total_grad_positions += int(rn.get("positions", 0))

        # Positive counterfactual / on-policy winner paired against the failure!
        win_ids: list[int] | None = None
        win_kind = ""
        gold_resp = _build_gold_swe_turn1_response(task)
        if gold_resp is not None and _verify_candidate_response_in_sandbox(task, gold_resp):
            win_ids = tok.encode_with_specials(gold_resp)
            win_kind = "gold_swe_tool_call"
            cf_gold_steps += 1
        elif ep["category"] == "terminal":
            cf_win = sample_onpolicy_winner_b4(sess, tok, task, p_ids)
            if cf_win is not None:
                win_ids = cf_win
                win_kind = "onpolicy_b4_cf_win"
                cf_tree_wins += 1
            elif ep["total_tool_calls"] == 0:
                insp = '<tool_call>\n{"name": "bash", "arguments": {"command": "ls -la"}}\n</tool_call>'
                win_ids = tok.encode_with_specials(insp)
                win_kind = "tool_call_bootstrap"

        if win_ids is not None and len(win_ids) >= 4:
            do_ev = 1 if (len(probes) < 8) else 0
            rp = _run_grpo_step(sess, p_ids, win_ids, lr=lr_pos, adv=1.00, do_eval=do_ev, max_resp_toks=64)
            if rp.get("ok"):
                pos_steps += 1
                total_grad_positions += int(rp.get("positions", 0))
                if do_ev:
                    probes.append(
                        {
                            "round": round_num,
                            "task_id": ep["task_id"],
                            "kind": win_kind,
                            "delta_logp": float(rp.get("delta_logp", 0.0)),
                        }
                    )
                    sys.stderr.write(
                        f"[rlvr-r{round_num}] step={idx + 1} {ep['task_id']} ({win_kind}) "
                        f"delta_logp={float(rp.get('delta_logp', 0.0)):+.6f}\n"
                    )
                    sys.stderr.flush()

    return {
        "round": round_num,
        "pos_steps": pos_steps,
        "neg_steps": neg_steps,
        "cf_gold_steps": cf_gold_steps,
        "cf_tree_wins": cf_tree_wins,
        "self_imitate_steps": self_imitate_steps,
        "total_grad_positions": total_grad_positions,
        "probes": probes,
        "wall_s": round(time.perf_counter() - t0, 2),
    }


def apply_terminus2_json_anchor_steps(
    sess: FastQ2ShadowSession,
    tok: PureStdlibQwen4Tokenizer,
    lr: float,
) -> list[dict[str, Any]]:
    """Train concise valid Terminus-2 JSON formatting on synthetic (non-anchor) prompts."""
    examples = [
        (
            'Respond with JSON only containing keys "analysis", "plan", and "commands" to list /tmp/logs.',
            '{"analysis":"Need to inspect /tmp/logs.","plan":"Run ls on /tmp/logs.","commands":[{"keystrokes":"ls -la /tmp/logs\\n","duration":0.1}]}',
        ),
        (
            'Respond with JSON only containing keys "analysis", "plan", and "commands" to write ok to /tmp/out.txt.',
            '{"analysis":"Create /tmp/out.txt with ok.","plan":"Use printf redirection.","commands":[{"keystrokes":"printf ok > /tmp/out.txt\\n","duration":0.1}]}',
        ),
        (
            'Respond with JSON only containing keys "analysis", "plan", and "commands" to check disk usage.',
            '{"analysis":"Need disk usage summary.","plan":"Execute df -h.","commands":[{"keystrokes":"df -h\\n","duration":0.1}]}',
        ),
    ]
    out: list[dict[str, Any]] = []
    for i, (prompt, target) in enumerate(examples):
        p_str = format_qwen4_chat_prompt(
            [{"role": "user", "content": prompt}], tools=None, enable_thinking=False, preserve_thinking=False
        )
        p_ids = tok.encode_with_specials(p_str)
        r_ids = tok.encode_with_specials(target)
        r = _run_grpo_step(sess, p_ids, r_ids, lr=lr, adv=0.80, do_eval=1 if i == 0 else 0, max_resp_toks=64)
        if r.get("ok"):
            out.append({"idx": i, "delta_logp": float(r.get("delta_logp", 0.0))})
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave P4 On-Policy RLVR on Upgraded Q2 Engine + 24-Task Strict A/B")
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--pack-file", required=True)
    ap.add_argument("--base-mlora", required=True, help="Starting certified 6-crystal mLoRA cartridge")
    ap.add_argument("--pool", required=True, help="Disjoint train(48)/eval(24) pool JSON")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--vram-cache-mb", type=int, default=2200)
    ap.add_argument("--lr-pos", type=float, default=0.0007)
    ap.add_argument("--lr-neg", type=float, default=0.0004)
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_mlora = Path(args.base_mlora)
    raw_trained_path = out_dir / "qwen4_onpolicy_rlvr_raw.mlora.hwm1"
    promoted_path = out_dir / "qwen4_openevals_onpolicy_rlvr_v2.mlora.hwm1"

    pool_data = json.loads(Path(args.pool).read_text(encoding="utf-8"))
    all_pool = pool_data.get("tasks", pool_data) if isinstance(pool_data, dict) else pool_data
    train_tasks = [t for t in all_pool if str(t.get("split", "")) == "train"]
    eval_tasks = [t for t in all_pool if str(t.get("split", "")) == "eval"]

    train_ids = {str(t.get("id") or t.get("task_id")) for t in train_tasks}
    eval_ids = {str(t.get("id") or t.get("task_id")) for t in eval_tasks}
    overlap = sorted(train_ids & eval_ids)
    if overlap:
        raise RuntimeError(f"CONTAMINATION: train/eval overlap detected: {overlap}")

    tok = PureStdlibQwen4Tokenizer(Path(args.model_dir))
    sess = FastQ2ShadowSession(
        Path(args.binary), Path(args.model_dir), Path(args.pack_file), vram_cache_mb=args.vram_cache_mb
    )

    try:
        # 0. Mount starting certified 6-crystal cartridge
        mr = sess.send(f"MOUNT_N2_MLORA {base_mlora}")
        if not mr.get("ok"):
            raise RuntimeError(f"MOUNT_N2_MLORA base failed: {mr}")

        # 1. Round 1 On-Policy B=4 Rollouts across ALL 48 strictly disjoint train tasks
        r1_roll = rollout_tasks_onpolicy_b4(sess, tok, train_tasks, tag="rlvr-r1-roll")
        r1_upd = apply_contrastive_grpo_round(
            sess, tok, r1_roll["episodes"], round_num=1, lr_pos=args.lr_pos, lr_neg=args.lr_neg, reinforce_winners=True
        )
        t2_anchor_upd = apply_terminus2_json_anchor_steps(sess, tok, lr=args.lr_pos * 0.85)

        # 2. Round 2 N3a Frontier Re-Rollout ONLY on Round-1 failed train tasks (0 wasted mastered rollouts!)
        r1_failed_tasks = [ep["task"] for ep in r1_roll["episodes"] if not ep["passed"]]
        if r1_failed_tasks:
            r2_roll = rollout_tasks_onpolicy_b4(sess, tok, r1_failed_tasks, tag="rlvr-r2-front")
            r2_upd = apply_contrastive_grpo_round(
                sess,
                tok,
                r2_roll["episodes"],
                round_num=2,
                lr_pos=args.lr_pos * 0.75,
                lr_neg=args.lr_neg * 0.75,
                reinforce_winners=True,
            )
        else:
            r2_roll = {"passed": 0, "total": 0, "pass_pct": 100.0, "zero_call_failures": 0, "wall_s": 0.0}
            r2_upd = {"round": 2, "pos_steps": 0, "neg_steps": 0, "total_grad_positions": 0, "probes": [], "wall_s": 0.0}

        # 3. Live NC-POISON WAL Bisection & Save raw on-policy trained cartridge
        wal_nc = run_wal_poison_nc_n4(sess, tok)
        sv = sess.send(f"SAVE_N2_MLORA {raw_trained_path}")
        if not sv.get("ok"):
            raise RuntimeError(f"SAVE_N2_MLORA failed: {sv}")

        # 4. K=4 N5 Speculative Lookahead Delta-Blend Selection on Anchors + 4-task disjoint train frontier slice
        sess.send("UNMOUNT_N2_MLORA")
        base_anchors = run_anchor_suite(sess, tok)
        frontier_slice = r1_failed_tasks[:4] if len(r1_failed_tasks) >= 4 else train_tasks[:4]
        k4_specs = [
            ("k1_blend_0.35x", 0.35),
            ("k2_blend_0.65x", 0.65),
            ("k3_blend_0.85x", 0.85),
            ("k4_full_1.00x", 1.00),
        ]
        k4_results: list[dict[str, Any]] = []
        best_path = raw_trained_path
        best_name = "k4_full_1.00x"
        best_score = -10000
        for cname, mult in k4_specs:
            cp = out_dir / f"{cname}.mlora.hwm1"
            blend_mlora_cartridges(base_mlora, raw_trained_path, cp, mult)
            mr_c = sess.send(f"MOUNT_N2_MLORA {cp}")
            if not mr_c.get("ok"):
                raise RuntimeError(f"Mount failed for {cname}: {mr_c}")
            anc = run_anchor_suite(sess, tok)
            fr = rollout_tasks_onpolicy_b4(sess, tok, frontier_slice, tag=f"k4-{cname}")
            score = fr["passed"] * 200 + anc["passed"] * 100 - anc["cjk_leaks"] * 50 - fr["zero_call_failures"] * 40
            k4_results.append(
                {
                    "candidate": cname,
                    "delta_mult": mult,
                    "anchors_passed": anc["passed"],
                    "anchors_total": anc["total"],
                    "anchor_cjk": anc["cjk_leaks"],
                    "frontier_passed": fr["passed"],
                    "frontier_total": fr["total"],
                    "frontier_zero_call_failures": fr["zero_call_failures"],
                    "score": score,
                }
            )
            if anc["passed"] >= base_anchors["passed"] and anc["cjk_leaks"] == 0 and score > best_score:
                best_score = score
                best_path = cp
                best_name = cname

        promoted_path.write_bytes(best_path.read_bytes())
        tamper_info = verify_tamper_128(sess, promoted_path)

        # 5. Full 24-Task Strictly Held-Out OpenEvals A/B Shootout on Upgraded Q2 Engine
        arm_a = evaluate_24_strict_batched_b4("arm_a_base_q2_strict_24", sess, tok, eval_tasks, mlora_path=None)
        arm_b = evaluate_24_strict_batched_b4(
            "arm_b_onpolicy_rlvr_v2_strict_24", sess, tok, eval_tasks, mlora_path=promoted_path
        )
        vram = read_gpu_vram_mib(sess.proc.pid)
        mem = read_proc_mem_status()
    finally:
        sess.close()

    all_probes = list(r1_upd["probes"]) + list(r2_upd["probes"])
    pos_deltas = [p["delta_logp"] for p in all_probes if p["delta_logp"] > 0.0]
    anchor_non_reg = arm_b["anchors"]["passed"] >= arm_a["anchors"]["passed"]
    delta_comb = round(arm_b["combined_index_50_50"] - arm_a["combined_index_50_50"], 2)
    promoted = bool(
        arm_b["combined_index_50_50"] >= arm_a["combined_index_50_50"]
        and anchor_non_reg
        and arm_b["cjk_leaks"] == 0
        and tamper_info["caught"] == 128
        and wal_nc["status"] == "PASS"
        and len(pos_deltas) >= 1
    )

    receipt = {
        "wave": "P4-onpolicy-rlvr-qspeed-v2",
        "model_id": "qwen4-35b-a3b-softspace-1t-shadow",
        "engine_provider": "jolt",
        "engine_upgrades": "Wave Q2 grouped __dp4a() + per-layer CUDA Graphs + 4-row AVX2 --cpu-cold + B=4 RUN_MULTI_TASK",
        "status": "PASS" if promoted else "REVIEW",
        "promoted_to_submission": promoted,
        "strictly_disjoint_split": {
            "train_tasks": len(train_tasks),
            "eval_tasks": len(eval_tasks),
            "overlap_count": 0,
        },
        "onpolicy_training": {
            "round1_rollout": {
                "passed": r1_roll["passed"],
                "total": r1_roll["total"],
                "pass_pct": r1_roll["pass_pct"],
                "zero_call_failures": r1_roll["zero_call_failures"],
                "agg_decode_tok_s": r1_roll["agg_decode_tok_s"],
                "wall_s": r1_roll["wall_s"],
            },
            "round1_grpo_update": r1_upd,
            "terminus2_anchor_steps": t2_anchor_upd,
            "round2_frontier_rollout": {
                "passed": r2_roll["passed"],
                "total": r2_roll["total"],
                "pass_pct": r2_roll["pass_pct"],
                "zero_call_failures": r2_roll["zero_call_failures"],
                "wall_s": r2_roll["wall_s"],
            },
            "round2_grpo_update": r2_upd,
            "total_grad_positions": r1_upd["total_grad_positions"] + r2_upd["total_grad_positions"],
            "positive_delta_logp_probes": f"{len(pos_deltas)}/{len(all_probes)}",
        },
        "wal_poison_bisection_nc": wal_nc,
        "k4_n5_lookahead_soup": {
            "base_anchors_passed": base_anchors["passed"],
            "selected_winner": best_name,
            "candidates": k4_results,
        },
        "hwm1_tamper_and_hotswap": tamper_info,
        "strict_24task_ab_shootout": {
            "heldout_tasks_evaluated": len(eval_tasks),
            "arm_a_base": arm_a,
            "arm_b_onpolicy_rlvr_v2": arm_b,
            "delta_combined_pts": delta_comb,
            "delta_swe_pts": round(arm_b["swe_pct"] - arm_a["swe_pct"], 2),
            "delta_terminal_pts": round(arm_b["terminal_pct"] - arm_a["terminal_pct"], 2),
            "anchor_non_regression": anchor_non_reg,
        },
        "gpu_vram_mib": vram,
        "host_swap_kb": mem["swap_kb"],
        "total_wall_s": round(time.perf_counter() - t0, 2),
    }
    rp = Path(args.receipt)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0 if promoted else 1


if __name__ == "__main__":
    raise SystemExit(main())
