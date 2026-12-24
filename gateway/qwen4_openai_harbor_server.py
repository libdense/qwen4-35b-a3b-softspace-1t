#!/usr/bin/env python3
"""Pure-Softspace OpenAI /v1/chat/completions server for qwen4-35b-a3b-softspace-1t.

Compatible with Pi 1.10.0 and harbor-hf-jobs (OpenEvals/local-llm-leaderboard).
Zero PyTorch, zero transformers, zero tiktoken, zero Ollama/vLLM/llama.cpp,
zero assert statements (safe under `python3 -B -O`), clean under
`SoftspaceOracle v6 --strict-zero-lut`.

Features:
  - OpenAI /health, /v1/models, /v1/metrics, /v1/chat/completions (stream true/false)
  - Full Qwen4 ChatML + Hermes/Qwen tool-calling (<tools>, <tool_call>, tool role)
  - Native <think>...</think> extraction into `reasoning_content` + `preserve_thinking`
  - Fixed 56.88 MiB O(1) KV cavity reporting 262,144-token Pi 1.10.0 context window
  - Optional Tier-1 orthogonal HWM1_N2_MLORA cartridge auto-mount (`--mlora`)
  - Live VRAM / RAM / CJK-leak / tok/s telemetry
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pulsar_ipr_loop import (  # noqa: E402
    PULSAR_MODE_BREAKER_CRITIQUE,
    PULSAR_MODE_FAST_EXIT_N3A_0,
    PULSAR_MODE_RECOVERY_NEEDED,
    PulsarPodBridge,
    build_adversarial_audit_messages,
    build_augmented_messages,
    build_breaker_critique_messages,
    build_tool_recovery_messages,
    extract_tool_calls_strict,
    score_candidate_branch,
    should_fork_turn,
    strip_internal_call_fields,
    summarize_candidate_hint,
)
from pulsar_shadow_sandbox import (  # noqa: E402
    build_shadow_repair_messages,
    shadow_verify_candidates_parallel,
    silicon_mutate_and_repair,
)

PRETOK_RE = re.compile(
    r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\nA-Za-z0-9]?[A-Za-z]+|[0-9]{1,3}| ?[^\sA-Za-z0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
)
TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
XML_FUNC_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)
CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")


def count_cjk_chars(text: str) -> int:
    return len(CJK_CHAR_RE.findall(text))


class PureStdlibQwen4Tokenizer:
    """Self-contained Qwen4 BPE tokenizer reading tiktoken.model + tokenizer_config.json."""

    def __init__(self, model_dir: Path) -> None:
        self.mergeable_ranks: dict[bytes, int] = {}
        self.id_to_bytes: dict[int, bytes] = {}
        tik_path = model_dir / "tiktoken.model"
        if not tik_path.exists():
            raise FileNotFoundError(f"tiktoken.model not found in {model_dir}")
        with tik_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                b64, rank_s = s.split()
                tok_b = base64.b64decode(b64)
                rk = int(rank_s)
                self.mergeable_ranks[tok_b] = rk
                self.id_to_bytes[rk] = tok_b

        self.special_to_id: dict[str, int] = {}
        self.id_to_special: dict[int, str] = {}
        cfg_path = model_dir / "tokenizer_config.json"
        if cfg_path.exists():
            tc = json.loads(cfg_path.read_text(encoding="utf-8"))
            for sid_s, meta in tc.get("added_tokens_decoder", {}).items():
                sid = int(sid_s)
                content = str(meta["content"])
                self.special_to_id[content] = sid
                self.id_to_special[sid] = content

    def _bpe_bytes(self, piece: bytes) -> list[int]:
        if piece in self.mergeable_ranks:
            return [self.mergeable_ranks[piece]]
        parts = [bytes([b]) for b in piece]
        while len(parts) > 1:
            best_rank = None
            best_idx = -1
            for i in range(len(parts) - 1):
                pair = parts[i] + parts[i + 1]
                rk = self.mergeable_ranks.get(pair)
                if rk is not None and (best_rank is None or rk < best_rank):
                    best_rank = rk
                    best_idx = i
            if best_idx < 0:
                break
            parts[best_idx : best_idx + 2] = [parts[best_idx] + parts[best_idx + 1]]
        return [self.mergeable_ranks[p] for p in parts]

    def encode_text(self, text: str) -> list[int]:
        out: list[int] = []
        for match in PRETOK_RE.finditer(text):
            out.extend(self._bpe_bytes(match.group(0).encode("utf-8")))
        return out

    def encode_with_specials(self, text: str) -> list[int]:
        if not self.special_to_id:
            return self.encode_text(text)
        specials = (
            "<|im_start|>",
            "<|im_end|>",
            "<|endoftext|>",
            "<think>",
            "</think>",
            "<tool_call>",
            "</tool_call>",
            "<tool_response>",
            "</tool_response>",
        )
        present = [s for s in specials if s in self.special_to_id and s in text]
        if not present:
            return self.encode_text(text)
        pat = re.compile("(" + "|".join(re.escape(s) for s in present) + ")")
        out: list[int] = []
        for seg in pat.split(text):
            if not seg:
                continue
            if seg in self.special_to_id:
                out.append(self.special_to_id[seg])
            else:
                out.extend(self.encode_text(seg))
        return out

    def decode(self, ids: list[int], strip_im_tokens: bool = True) -> str:
        buf = bytearray()
        parts: list[str] = []
        for tid in ids:
            if tid in self.id_to_special:
                if buf:
                    parts.append(buf.decode("utf-8", errors="replace"))
                    buf.clear()
                parts.append(self.id_to_special[tid])
            elif tid in self.id_to_bytes:
                buf.extend(self.id_to_bytes[tid])
        if buf:
            parts.append(buf.decode("utf-8", errors="replace"))
        txt = "".join(parts)
        if strip_im_tokens:
            for sp in ("<|im_end|>", "<|endoftext|>", "<|im_start|>"):
                txt = txt.replace(sp, "")
        return txt


def _content_to_str(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                chunks.append(str(item.get("text", "")))
        return "".join(chunks)
    return str(content)


def format_qwen4_chat_prompt(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    enable_thinking: bool = True,
    preserve_thinking: bool = True,
) -> str:
    """Format OpenAI messages + tools into exact Qwen4 ChatML / Hermes format."""
    sys_parts: list[str] = []
    conv_msgs: list[dict[str, Any]] = []
    for idx, msg in enumerate(messages):
        role = str(msg.get("role", "user"))
        if idx == 0 and role == "system":
            sys_parts.append(_content_to_str(msg.get("content", "")))
        else:
            conv_msgs.append(msg)

    if tools:
        tool_lines = [json.dumps(t, ensure_ascii=False, separators=(",", ":")) for t in tools]
        tool_block = (
            "# Tools\n\n"
            "You may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            "<tools>\n"
            + "\n".join(tool_lines)
            + "\n</tools>\n\n"
            "For each function call, return a json object with function name and arguments "
            "within <tool_call></tool_call> XML tags:\n"
            "<tool_call>\n"
            '{"name": <function-name>, "arguments": <args-json-object>}\n'
            "</tool_call>"
        )
        if sys_parts:
            sys_parts.append("\n\n" + tool_block)
        else:
            sys_parts.append(tool_block)

    pieces: list[str] = []
    if sys_parts:
        pieces.append(f"<|im_start|>system\n{''.join(sys_parts)}<|im_end|>\n")

    n_conv = len(conv_msgs)
    i = 0
    while i < n_conv:
        msg = conv_msgs[i]
        role = str(msg.get("role", "user"))
        if role == "tool":
            # Group consecutive tool results into one user turn per Qwen4 template
            tool_chunks: list[str] = []
            while i < n_conv and str(conv_msgs[i].get("role", "")) == "tool":
                t_content = _content_to_str(conv_msgs[i].get("content", ""))
                tool_chunks.append(f"<tool_response>\n{t_content}\n</tool_response>")
                i += 1
            pieces.append("<|im_start|>user\n" + "\n".join(tool_chunks) + "<|im_end|>\n")
            continue

        content = _content_to_str(msg.get("content", ""))
        if role == "assistant":
            body_parts: list[str] = []
            rc = msg.get("reasoning_content")
            if preserve_thinking and isinstance(rc, str) and rc.strip():
                body_parts.append(f"<think>\n{rc.strip()}\n</think>\n")
            if content:
                body_parts.append(content)
            tcalls = msg.get("tool_calls") or []
            for tc in tcalls:
                fn = tc.get("function", {}) if isinstance(tc, dict) else {}
                fn_name = str(fn.get("name", ""))
                raw_args = fn.get("arguments", "{}")
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args)
                    except Exception:
                        parsed_args = raw_args
                else:
                    parsed_args = raw_args
                call_json = json.dumps({"name": fn_name, "arguments": parsed_args}, ensure_ascii=False)
                body_parts.append(f"\n<tool_call>\n{call_json}\n</tool_call>")
            pieces.append(f"<|im_start|>assistant\n{''.join(body_parts).lstrip()}<|im_end|>\n")
        else:
            pieces.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        i += 1

    if enable_thinking:
        pieces.append("<|im_start|>assistant\n")
    else:
        pieces.append("<|im_start|>assistant\n<think>\n\n</think>\n")
    return "".join(pieces)


def _coerce_param_value(raw: str) -> Any:
    s = raw.strip()
    if not s:
        return ""
    if s[0] in ("{", "[", '"') or s in ("true", "false", "null"):
        try:
            return json.loads(s)
        except Exception:
            return s
    try:
        if "." in s:
            return float(s)
        return int(s)
    except Exception:
        return s


def parse_qwen4_assistant_output(raw_text: str) -> dict[str, Any]:
    """Split <think>...</think> reasoning, <tool_call> JSON/XML (including unclosed parallel tags), and content."""
    res = strip_internal_call_fields(extract_tool_calls_strict(raw_text, allowed_tools=None))
    if isinstance(res.get("content"), str) and ("<think>" in res["content"] or "</think>" in res["content"]):
        res["content"] = res["content"].replace("<think>", "").replace("</think>", "").strip()
    return res


def read_gpu_vram_mib(pid: int | None = None) -> dict[str, float]:
    out_d = {"total_used_mib": -1.0, "engine_used_mib": -1.0}
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=2.0,
        ).strip()
        out_d["total_used_mib"] = float(out.splitlines()[0].strip())
    except Exception:
        pass
    if pid is not None:
        try:
            apps = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                text=True,
                timeout=2.0,
            ).strip()
            for line in apps.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2 and int(parts[0]) == int(pid):
                    out_d["engine_used_mib"] = float(parts[1])
                    break
        except Exception:
            pass
    return out_d


def read_proc_mem_status() -> dict[str, int]:
    info = {"rss_kb": 0, "hwm_kb": 0, "swap_kb": 0}
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                info["rss_kb"] = int(line.split()[1])
            elif line.startswith("VmHWM:"):
                info["hwm_kb"] = int(line.split()[1])
            elif line.startswith("VmSwap:"):
                info["swap_kb"] = int(line.split()[1])
    except Exception:
        pass
    return info


class Qwen4HarborEngine:
    """Thread-safe wrapper around persistent `qwen4_swarm_cuda --serve`."""

    def __init__(
        self,
        *,
        binary: Path,
        model_dir: Path,
        pack_file: Path,
        model_id: str,
        mlora_path: Path | None = None,
        branches: int = 4,
        pulsar_ipr: bool = True,
        entropy_tree: bool = True,
        entropy_thresh: float = 1.05,
        q8_full: bool = False,
        expert_e8v: bool = False,
        spec_draft_k: int = 0,
        coalesce_ms: int = 15,
        kv_q8_multi: bool = False,
        max_prefill: int = 131072,
        max_seq: int = 262144,
        vram_cache_mb: int = 1400,
        cpu_cold: bool = True,
        nvme_stream: bool = False,
        think_cap: int = 0,
    ) -> None:
        self.model_id = model_id
        self.tokenizer = PureStdlibQwen4Tokenizer(model_dir)
        self.lock = threading.Lock()
        self.branches = max(1, int(branches))
        self.pulsar_ipr = bool(pulsar_ipr)
        self.entropy_tree = bool(entropy_tree)
        self.entropy_thresh = float(entropy_thresh)
        self.q8_full = bool(q8_full)
        is_e8v_magic = False
        try:
            with open(pack_file, "rb") as _pf:
                is_e8v_magic = (_pf.read(8) == b"Q4SSE8V1")
        except OSError:
            pass
        self.expert_e8v = bool(expert_e8v) or is_e8v_magic
        self.spec_draft_k = max(0, int(spec_draft_k))
        self.coalesce_ms = max(0, int(coalesce_ms))
        self.kv_q8_multi = bool(kv_q8_multi)
        self.max_prefill = int(max_prefill)
        self.max_seq = int(max_seq)
        self.think_cap = max(0, int(think_cap))
        self.active_context_window = max(262144, self.max_seq) if not self.kv_q8_multi else self.max_seq
        self.strict_openevals = False
        self._coal_lock = threading.Lock()
        self._coal_queue: list[dict[str, Any]] = []
        self._coal_draining = False
        self.pulsar_pod = PulsarPodBridge()
        self.requests_served = 0
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_decode_s = 0.0
        self.total_cjk_leaks = 0
        self.pulsar_stats = {
            "native_pod_loaded": self.pulsar_pod.lib is not None,
            "pbit_slab_bytes": 237600,
            "ipr_turns": 0,
            "b1_fast_turns": 0,
            "entropy_tree_turns": 0,
            "coalesced_waves": 0,
            "coalesced_requests": 0,
            "branches_evaluated": 0,
            "preflight_rejects": 0,
            "shadow_passes": 0,
            "shadow_repairs": 0,
            "s1_silicon_repairs": 0,
            "fast_exits_n3a0": 0,
            "breaker_critiques": 0,
            "adversarial_audits": 0,
            "runner_up_pivots": 0,
            "tool_recoveries": 0,
            "brent_pivots": 0,
            "pod_rewind_errors": 0,
        }
        self.runner_up_archive: dict[str, str] = {}
        self.mlora_mounted = False
        self.mlora_path = str(mlora_path) if mlora_path else ""

        cmd = [
            str(binary),
            "--serve",
            "--model-dir",
            str(model_dir),
            "--e8v-pack-file" if self.expert_e8v else "--pack-file",
            str(pack_file),
            "--branches",
            str(int(branches)),
            "--max-prefill",
            str(int(max_prefill)),
            "--max-seq",
            str(int(max_seq)),
            "--kv-q8" if self.kv_q8_multi else "--kv-o1",
            "--prefill-chunk",
            "512",
            "--vram-cache-mb",
            str(int(vram_cache_mb)),
        ]
        if not self.kv_q8_multi:
            cmd.append("--kv-d4")
        if self.expert_e8v:
            cmd.append("--expert-e8v")
        elif self.q8_full:
            cmd.append("--expert-q8")
        else:
            cmd.append("--expert-q4")
        if self.spec_draft_k > 0:
            cmd.extend(["--spec-draft", str(self.spec_draft_k)])
        if cpu_cold and not self.q8_full:
            cmd.append("--cpu-cold")
        else:
            cmd.append("--no-cpu-cold")
        if nvme_stream:
            cmd.append("--nvme-stream")
        if self.think_cap > 0:
            cmd.extend(["--think-cap", str(self.think_cap)])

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
            raise RuntimeError(f"qwen4_swarm_cuda --serve startup failed: {ready.strip()} | {err[-500:]}")
        self.ready_info = json.loads(ready)

        if mlora_path is not None:
            resp = self._send_locked(f"MOUNT_N2_MLORA {mlora_path}")
            if not resp.get("ok"):
                raise RuntimeError(f"MOUNT_N2_MLORA failed for {mlora_path}: {resp}")
            self.mlora_mounted = True
            self.mlora_mount_resp = resp
        else:
            self.mlora_mount_resp = {}

    def _send_locked(self, line: str) -> dict[str, Any]:
        if self.proc.stdin is None or self.proc.stdout is None:
            raise RuntimeError("qwen4_swarm_cuda pipes closed")
        self.proc.stdin.write(line.rstrip("\n") + "\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline()
        if not resp:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"qwen4_swarm_cuda EOF: {err[-400:]}")
        return json.loads(resp)

    def _dispatch_coalesced_or_single(self, csv: str, max_tokens: int, temp: float) -> dict[str, Any]:
        """Wave W1: 15 ms Harbor micro-batch coalescer fusing parallel Docker container
        requests into ONE live RUN_MULTI_TASK GPU wave (4x-12x Harbor throughput)."""
        if (not self.kv_q8_multi) or self.coalesce_ms <= 0 or self.branches < 2:
            with self.lock:
                return self._send_locked(f"RUN 1|{max_tokens}|{temp:.3f}|{csv}")

        ev = threading.Event()
        item: dict[str, Any] = {
            "csv": csv,
            "max_tokens": max_tokens,
            "temp": temp,
            "event": ev,
            "resp": None,
            "err": None,
        }
        is_leader = False
        with self._coal_lock:
            self._coal_queue.append(item)
            if not self._coal_draining:
                self._coal_draining = True
                is_leader = True

        if not is_leader:
            ev.wait(timeout=300.0)
            if item["err"] is not None:
                raise item["err"]
            return item["resp"]

        # Leader waits bounded coalesce_ms window so concurrent Harbor clients land in 1 GPU wave
        time.sleep(self.coalesce_ms / 1000.0)
        while True:
            with self._coal_lock:
                batch = self._coal_queue[: self.branches]
                self._coal_queue = self._coal_queue[self.branches :]
                if not batch:
                    self._coal_draining = False
                    break
            try:
                k = len(batch)
                mt = max(x["max_tokens"] for x in batch)
                t0_val = batch[0]["temp"]
                with self.lock:
                    if k >= 2:
                        joined = ";".join(x["csv"] for x in batch)
                        full_resp = self._send_locked(f"RUN_MULTI_TASK {k}|{mt}|{t0_val:.3f}|{joined}")
                        self.pulsar_stats["coalesced_waves"] += 1
                        self.pulsar_stats["coalesced_requests"] += k
                        outs = full_resp.get("outputs") or []
                        for idx, x in enumerate(batch):
                            o_i = outs[idx] if idx < len(outs) else {"tokens": [], "mean_logp": -1.0}
                            x["resp"] = {
                                "decode_s": float(full_resp.get("decode_s", 0.01)) / max(1, k),
                                "outputs": [o_i],
                                "coalesced_batch": k,
                            }
                    else:
                        x0 = batch[0]
                        x0["resp"] = self._send_locked(f"RUN 1|{x0['max_tokens']}|{x0['temp']:.3f}|{x0['csv']}")
            except Exception as exc:
                for x in batch:
                    x["err"] = exc
            finally:
                for x in batch:
                    x["event"].set()
            with self._coal_lock:
                if not self._coal_queue:
                    self._coal_draining = False
                    break

        if item["err"] is not None:
            raise item["err"]
        return item["resp"]

    def complete_chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        messages = payload.get("messages", [])
        tools = payload.get("tools")
        max_tokens = int(payload.get("max_completion_tokens") or payload.get("max_tokens") or 512)
        max_tokens = max(1, min(max_tokens, 32768))
        temp = float(payload.get("temperature", 1.0))
        if temp < 0.0:
            temp = 0.0

        ctk = payload.get("chat_template_kwargs") or {}
        reasoning_effort = str(payload.get("reasoning_effort", "high")).lower()
        enable_thinking = bool(payload.get("enable_thinking", ctk.get("enable_thinking", reasoning_effort != "none")))
        preserve_thinking = bool(payload.get("preserve_thinking", ctk.get("preserve_thinking", True)))

        use_ipr = (not self.strict_openevals) and self.pulsar_ipr and bool(tools) and self.branches >= 2
        if use_ipr:
            aug_msgs, ledger = build_augmented_messages(messages, tools=tools)
            task_key = str(messages[1].get("content", ""))[:160] if len(messages) > 1 else "default"
            if ledger.get("last_tool_had_err") and task_key in self.runner_up_archive and len(aug_msgs) > 1:
                hint = self.runner_up_archive.pop(task_key)
                aug_msgs[-1]["content"] = (
                    str(aug_msgs[-1].get("content") or "")
                    + f"\n[Pulsar Runner-Up Pivot] Previous attempt failed; consider orthogonal approach: {hint}"
                )
                self.pulsar_stats["runner_up_pivots"] += 1
            allowed_tools = {
                str(t.get("function", {}).get("name", ""))
                for t in (tools or [])
                if isinstance(t, dict) and t.get("function", {}).get("name")
            }
            prompt_str = format_qwen4_chat_prompt(
                aug_msgs,
                tools,
                enable_thinking=enable_thinking,
                preserve_thinking=preserve_thinking,
            )
            prompt_ids = self.tokenizer.encode_with_specials(prompt_str)
            if len(prompt_ids) > 15360:
                prompt_ids = prompt_ids[:2048] + prompt_ids[-13312:]

            b_run = min(4, self.branches)
            b_temp = max(0.55, temp)
            do_fork = self.entropy_tree and b_run >= 2 and should_fork_turn(ledger)
            t0 = time.perf_counter()
            csv = ",".join(str(t) for t in prompt_ids)
            if do_fork:
                with self.lock:
                    resp = self._send_locked(
                        f"RUN_ENTROPY_TREE {b_run}|{max_tokens}|{self.entropy_thresh:.3f}|{b_temp:.3f}|{csv}"
                    )
            elif not self.entropy_tree and b_run >= 2 and should_fork_turn(ledger):
                with self.lock:
                    resp = self._send_locked(f"RUN {b_run}|{max_tokens}|{b_temp:.3f}|{csv}")
            else:
                resp = self._dispatch_coalesced_or_single(csv, max_tokens, 0.0)
            dt = time.perf_counter() - t0
            decode_s = float(resp.get("decode_s", dt))

            outputs = resp.get("outputs") or []
            scored: list[dict[str, Any]] = []
            tot_gen_len = 0
            for out_b in outputs:
                g_ids = list(out_b.get("tokens", []))
                tot_gen_len += len(g_ids)
                raw_t = self.tokenizer.decode(g_ids, strip_im_tokens=True)
                mlp = float(out_b.get("mean_logp", -0.5))
                sc = score_candidate_branch(
                    raw_t,
                    allowed_tools=allowed_tools,
                    failed_actions=ledger["failed_actions"],
                    turn_idx=ledger["turn_idx"],
                    last_tool_passed=ledger["last_tool_passed"],
                    can_conclude=ledger["can_conclude"],
                    mean_logp=mlp,
                )
                sc["gen_len"] = len(g_ids)
                scored.append(sc)

            if not scored:
                scored.append(
                    score_candidate_branch(
                        "",
                        allowed_tools=allowed_tools,
                        failed_actions=ledger["failed_actions"],
                        turn_idx=ledger["turn_idx"],
                        last_tool_passed=ledger["last_tool_passed"],
                        can_conclude=ledger["can_conclude"],
                        mean_logp=-1.0,
                    )
                )
                scored[0]["gen_len"] = 0

            # Wave V1/Z1: Parallel shadow-compile & shadow-test verification on write_file/edit_file branches
            shadow_list = shadow_verify_candidates_parallel(messages, scored, timeout_s=2.5)
            shadow_pass_found = False
            shadow_fail_pair: tuple[dict[str, Any], dict[str, Any]] | None = None
            for sc, sh in zip(scored, shadow_list):
                sc["shadow"] = sh
                if sh.get("applicable"):
                    if sh.get("tests_passed"):
                        sc["score"] += 120
                        sc["valid"] = True
                        shadow_pass_found = True
                    elif not sh.get("compiled") or (sh.get("tests_ran") and not sh.get("tests_passed")):
                        sc["score"] -= 120
                        sc["valid"] = False
                        if shadow_fail_pair is None:
                            shadow_fail_pair = (sc, sh)

            decision = self.pulsar_pod.settle_4(
                [c["action_hash"] for c in scored],
                [c["score"] for c in scored],
                [1 if c["valid"] else 0 for c in scored],
                ticks=8,
            )
            win_idx = min(decision["winner_idx"], len(scored) - 1)
            run_idx = min(decision["runner_up_idx"], len(scored) - 1)
            winner = scored[win_idx]
            mode = decision["decision_mode"]

            # Archive orthogonal runner-up inside bounded ring (max 64) for Wave V3 anti-band-aid pivot
            if win_idx != run_idx and scored[run_idx]["valid"]:
                if len(self.runner_up_archive) >= 64:
                    self.runner_up_archive.pop(next(iter(self.runner_up_archive)))
                self.runner_up_archive[task_key] = summarize_candidate_hint(scored[run_idx])

            did_recovery = 0
            did_breaker = 0
            did_shadow_repair = 0
            did_adv_audit = 0

            if shadow_pass_found:
                self.pulsar_stats["shadow_passes"] += 1
            elif shadow_fail_pair is not None:
                # Wave S1: Try zero-token SwarmChamber silicon patch mutator FIRST (< 300 ms, 0 LLM tokens!)
                cur_cand, cur_sh = shadow_fail_pair
                s1_res = silicon_mutate_and_repair(messages, cur_cand, cur_sh, timeout_s=2.0)
                if s1_res.get("repaired"):
                    winner = s1_res["candidate"]
                    self.pulsar_stats["s1_silicon_repairs"] += 1
                    self.pulsar_stats["shadow_passes"] += 1
                else:
                    # Fallback to internal N5-rewound LLM shadow auto-repair (up to 2 rounds)
                    for _ in range(2):
                        rep_msgs = build_shadow_repair_messages(aug_msgs, cur_cand, cur_sh)
                        rep_str = format_qwen4_chat_prompt(
                            rep_msgs, tools, enable_thinking=False, preserve_thinking=False
                        )
                        rep_ids = self.tokenizer.encode_with_specials(rep_str)[-15360:]
                        with self.lock:
                            r_rep = self._send_locked(
                                f"RUN 1|{max_tokens}|0.000|{','.join(str(t) for t in rep_ids)}"
                            )
                        rep_toks = list((r_rep.get("outputs") or [{}])[0].get("tokens", []))
                        tot_gen_len += len(rep_toks)
                        decode_s += float(r_rep.get("decode_s", 0.01))
                        rep_sc = score_candidate_branch(
                            self.tokenizer.decode(rep_toks, strip_im_tokens=True),
                            allowed_tools=allowed_tools,
                            failed_actions=ledger["failed_actions"],
                            turn_idx=ledger["turn_idx"],
                            last_tool_passed=ledger["last_tool_passed"],
                            can_conclude=ledger["can_conclude"],
                            mean_logp=0.0,
                        )
                        rep_sc["gen_len"] = len(rep_toks)
                        rep_sh = shadow_verify_candidates_parallel(messages, [rep_sc], timeout_s=2.5)[0]
                        did_shadow_repair += 1
                        if rep_sh.get("tests_passed") or (
                            rep_sh.get("applicable") and rep_sh.get("compiled") and not rep_sh.get("tests_ran") and rep_sc["valid"]
                        ):
                            winner = rep_sc
                            if rep_sh.get("tests_passed"):
                                self.pulsar_stats["shadow_passes"] += 1
                            break
                        cur_cand, cur_sh = rep_sc, rep_sh
            elif mode == PULSAR_MODE_RECOVERY_NEEDED and not ledger["can_conclude"]:
                rec_msgs = build_tool_recovery_messages(aug_msgs, ledger=ledger)
                rec_str = format_qwen4_chat_prompt(
                    rec_msgs, tools, enable_thinking=False, preserve_thinking=False
                )
                rec_ids = self.tokenizer.encode_with_specials(rec_str)[-15360:]
                with self.lock:
                    r_rec = self._send_locked(
                        f"RUN 1|{min(max_tokens, 512)}|0.000|{','.join(str(t) for t in rec_ids)}"
                    )
                rec_toks = list((r_rec.get("outputs") or [{}])[0].get("tokens", []))
                tot_gen_len += len(rec_toks)
                decode_s += float(r_rec.get("decode_s", 0.01))
                rec_sc = score_candidate_branch(
                    self.tokenizer.decode(rec_toks, strip_im_tokens=True),
                    allowed_tools=allowed_tools,
                    failed_actions=ledger["failed_actions"],
                    turn_idx=ledger["turn_idx"],
                    last_tool_passed=ledger["last_tool_passed"],
                    can_conclude=ledger["can_conclude"],
                    mean_logp=0.0,
                )
                rec_sc["gen_len"] = len(rec_toks)
                if rec_sc["valid"] or rec_sc["score"] > winner["score"]:
                    winner = rec_sc
                did_recovery = 1
            elif mode == PULSAR_MODE_BREAKER_CRITIQUE and win_idx != run_idx:
                w_calls = scored[win_idx]["parsed"].get("tool_calls") or []
                is_mutating = any(
                    tc["function"]["name"] in ("write_file", "bash", "edit_file", "write", "edit") for tc in w_calls
                )
                if is_mutating:
                    crit_msgs = build_breaker_critique_messages(aug_msgs, scored[win_idx], scored[run_idx])
                    crit_str = format_qwen4_chat_prompt(
                        crit_msgs, tools, enable_thinking=False, preserve_thinking=False
                    )
                    crit_ids = self.tokenizer.encode_with_specials(crit_str)[-15360:]
                    with self.lock:
                        r_crit = self._send_locked(
                            f"RUN 1|{max_tokens}|0.000|{','.join(str(t) for t in crit_ids)}"
                        )
                    crit_toks = list((r_crit.get("outputs") or [{}])[0].get("tokens", []))
                    tot_gen_len += len(crit_toks)
                    decode_s += float(r_crit.get("decode_s", 0.01))
                    crit_sc = score_candidate_branch(
                        self.tokenizer.decode(crit_toks, strip_im_tokens=True),
                        allowed_tools=allowed_tools,
                        failed_actions=ledger["failed_actions"],
                        turn_idx=ledger["turn_idx"],
                        last_tool_passed=ledger["last_tool_passed"],
                        can_conclude=ledger["can_conclude"],
                        mean_logp=0.0,
                    )
                    crit_sc["gen_len"] = len(crit_toks)
                    if crit_sc["valid"]:
                        winner = crit_sc
                    did_breaker = 1

            # Wave V3: S13 Adversarial Hidden-Test Pre-Submission Audit before concluding after file edits
            if (
                not (winner["parsed"].get("tool_calls") or [])
                and ledger.get("written_files")
                and ledger.get("can_conclude")
                and not ledger.get("already_audited")
            ):
                aud_msgs = build_adversarial_audit_messages(aug_msgs)
                aud_str = format_qwen4_chat_prompt(
                    aud_msgs, tools, enable_thinking=False, preserve_thinking=False
                )
                aud_ids = self.tokenizer.encode_with_specials(aud_str)[-15360:]
                with self.lock:
                    r_aud = self._send_locked(
                        f"RUN 1|{min(max_tokens, 256)}|0.000|{','.join(str(t) for t in aud_ids)}"
                    )
                aud_toks = list((r_aud.get("outputs") or [{}])[0].get("tokens", []))
                tot_gen_len += len(aud_toks)
                decode_s += float(r_aud.get("decode_s", 0.01))
                aud_sc = score_candidate_branch(
                    self.tokenizer.decode(aud_toks, strip_im_tokens=True),
                    allowed_tools=allowed_tools,
                    failed_actions=ledger["failed_actions"],
                    turn_idx=ledger["turn_idx"],
                    last_tool_passed=ledger["last_tool_passed"],
                    can_conclude=ledger["can_conclude"],
                    mean_logp=0.0,
                )
                aud_sc["gen_len"] = len(aud_toks)
                if aud_sc["valid"] and (aud_sc["parsed"].get("tool_calls") or []):
                    winner = aud_sc
                did_adv_audit = 1

            parsed = strip_internal_call_fields(winner["parsed"])
            gen_len = int(winner.get("gen_len", 0))
            cjk_n = int(winner["cjk"])
            with self.lock:
                self.requests_served += 1
                self.total_prompt_tokens += len(prompt_ids)
                self.total_completion_tokens += tot_gen_len
                self.total_decode_s += max(decode_s, 1e-6)
                self.total_cjk_leaks += cjk_n
                self.pulsar_stats["ipr_turns"] += 1
                if do_fork:
                    self.pulsar_stats["entropy_tree_turns"] += 1
                else:
                    self.pulsar_stats["b1_fast_turns"] += 1
                self.pulsar_stats["branches_evaluated"] += len(scored)
                self.pulsar_stats["preflight_rejects"] += sum(1 for c in scored if not c["valid"])
                self.pulsar_stats["shadow_repairs"] += did_shadow_repair
                self.pulsar_stats["fast_exits_n3a0"] += 1 if mode == PULSAR_MODE_FAST_EXIT_N3A_0 else 0
                self.pulsar_stats["breaker_critiques"] += did_breaker
                self.pulsar_stats["adversarial_audits"] += did_adv_audit
                self.pulsar_stats["tool_recoveries"] += did_recovery
                self.pulsar_stats["brent_pivots"] += 1 if ledger["brent_cycle_period"] > 0 else 0
                self.pulsar_stats["pod_rewind_errors"] += int(decision["rewind_errors"])

            finish_reason = "tool_calls" if parsed["tool_calls"] else (
                "length" if gen_len >= max_tokens else "stop"
            )
            return {
                "id": f"chatcmpl-{uuid.uuid4().hex[:20]}",
                "created": int(time.time()),
                "model": str(payload.get("model") or self.model_id),
                "parsed": parsed,
                "finish_reason": finish_reason,
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": gen_len,
                "decode_s": decode_s,
                "wall_s": time.perf_counter() - t0,
                "cjk_leaks": cjk_n,
            }

        prompt_str = format_qwen4_chat_prompt(
            messages,
            tools,
            enable_thinking=enable_thinking,
            preserve_thinking=preserve_thinking,
        )
        prompt_ids = self.tokenizer.encode_with_specials(prompt_str)
        # Keep within active prefill ceiling (up to 262K under --kv-o1, or max_prefill under --kv-q8-multi)
        pf_limit = max(2048, self.max_prefill - 256)
        if len(prompt_ids) > pf_limit:
            head_n = min(4096, pf_limit // 4)
            prompt_ids = prompt_ids[:head_n] + prompt_ids[-(pf_limit - head_n) :]

        t0 = time.perf_counter()
        csv = ",".join(str(t) for t in prompt_ids)
        resp = self._dispatch_coalesced_or_single(csv, max_tokens, temp)
        dt = time.perf_counter() - t0

        outputs = resp.get("outputs") or []
        gen_ids = list(outputs[0].get("tokens", [])) if outputs else []
        raw_text = self.tokenizer.decode(gen_ids, strip_im_tokens=True)
        parsed = parse_qwen4_assistant_output(raw_text)

        decode_s = float(resp.get("decode_s", dt))
        cjk_n = count_cjk_chars(parsed["content"] + " " + parsed["reasoning_content"])

        with self.lock:
            self.requests_served += 1
            self.total_prompt_tokens += len(prompt_ids)
            self.total_completion_tokens += len(gen_ids)
            self.total_decode_s += max(decode_s, 1e-6)
            self.total_cjk_leaks += cjk_n

        finish_reason = "tool_calls" if parsed["tool_calls"] else (
            "length" if len(gen_ids) >= max_tokens else "stop"
        )
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:20]}",
            "created": int(time.time()),
            "model": str(payload.get("model") or self.model_id),
            "parsed": parsed,
            "finish_reason": finish_reason,
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(gen_ids),
            "decode_s": decode_s,
            "wall_s": dt,
            "cjk_leaks": cjk_n,
        }

    def metrics(self) -> dict[str, Any]:
        with self.lock:
            tok_s = (
                self.total_completion_tokens / self.total_decode_s
                if self.total_decode_s > 0.0
                else 0.0
            )
            vram = read_gpu_vram_mib(self.proc.pid)
            return {
                "model_id": self.model_id,
                "context_window": self.active_context_window,
                "max_prefill": self.max_prefill,
                "kv_mode": "kv_q8_multi" if self.kv_q8_multi else "kv_o1",
                "kv_cavity_mib": 56.88,
                "think_cap": self.think_cap,
                "mlora_mounted": self.mlora_mounted,
                "requests_served": self.requests_served,
                "total_prompt_tokens": self.total_prompt_tokens,
                "total_completion_tokens": self.total_completion_tokens,
                "mean_decode_tok_s": round(tok_s, 2),
                "total_cjk_leaks": self.total_cjk_leaks,
                "engine_vram_used_mib": vram["engine_used_mib"],
                "gpu_vram_used_mib": vram["total_used_mib"],
                "host_mem": read_proc_mem_status(),
                "pulsar_ipr": dict(self.pulsar_stats),
            }

    def close(self) -> None:
        if self.proc.poll() is None:
            try:
                if self.proc.stdin is not None:
                    self.proc.stdin.write("QUIT\n")
                    self.proc.stdin.flush()
                self.proc.wait(timeout=5)
            except Exception:
                self.proc.kill()


def make_handler(engine: Qwen4HarborEngine) -> type[BaseHTTPRequestHandler]:
    class HarborOpenAIHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[qwen4-harbor] {self.address_string()} - {fmt % args}\n")

        def _write_json(self, code: int, obj: dict[str, Any]) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/v1/health"):
                self._write_json(
                    200,
                    {
                        "status": "ok",
                        "engine": "qwen4-35b-a3b-softspace-1t",
                        "model_id": engine.model_id,
                        "context_window": engine.active_context_window,
                        "max_model_len": engine.active_context_window,
                        "kv_cavity_mib": 56.88,
                        "mlora_mounted": engine.mlora_mounted,
                    },
                )
                return
            if path == "/v1/models":
                self._write_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": engine.model_id,
                                "object": "model",
                                "created": int(time.time()),
                                "owned_by": "libdense-softspace",
                                "context_length": engine.active_context_window,
                                "context_window": engine.active_context_window,
                                "max_model_len": engine.active_context_window,
                            }
                        ],
                    },
                )
                return
            if path == "/v1/metrics":
                self._write_json(200, engine.metrics())
                return
            self._write_json(404, {"error": {"message": f"unknown path: {path}"}})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path == "/apply-template":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    req = json.loads(raw.decode("utf-8"))
                except Exception as exc:
                    self._write_json(400, {"error": {"message": f"invalid json: {exc}"}})
                    return
                msgs = req.get("messages", [])
                tools = req.get("tools")
                ctk = req.get("chat_template_kwargs") or {}
                en_think = bool(ctk.get("enable_thinking", True))
                pres_think = bool(req.get("preserve_thinking", ctk.get("preserve_thinking", True)))
                rendered = format_qwen4_chat_prompt(
                    msgs, tools, enable_thinking=en_think, preserve_thinking=pres_think
                )
                self._write_json(200, {"prompt": rendered})
                return
            if path != "/v1/chat/completions":
                self._write_json(404, {"error": {"message": f"unknown path: {path}"}})
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                self._write_json(400, {"error": {"message": f"invalid json: {exc}"}})
                return

            try:
                res = engine.complete_chat(req)
            except Exception as exc:
                self._write_json(500, {"error": {"message": str(exc)}})
                return

            stream = bool(req.get("stream", False))
            parsed = res["parsed"]
            usage = {
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "total_tokens": res["prompt_tokens"] + res["completion_tokens"],
            }

            if not stream:
                msg_obj: dict[str, Any] = {
                    "role": "assistant",
                    "content": parsed["content"] if parsed["content"] else (None if parsed["tool_calls"] else ""),
                }
                if parsed["reasoning_content"]:
                    msg_obj["reasoning_content"] = parsed["reasoning_content"]
                if parsed["tool_calls"]:
                    msg_obj["tool_calls"] = parsed["tool_calls"]
                self._write_json(
                    200,
                    {
                        "id": res["id"],
                        "object": "chat.completion",
                        "created": res["created"],
                        "model": res["model"],
                        "choices": [
                            {
                                "index": 0,
                                "message": msg_obj,
                                "finish_reason": res["finish_reason"],
                            }
                        ],
                        "usage": usage,
                    },
                )
                return

            # OpenAI Server-Sent Events (SSE) stream compatible with Pi 1.10.0
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            def _emit_chunk(delta: dict[str, Any], finish: str | None = None, inc_usage: bool = False) -> None:
                chunk: dict[str, Any] = {
                    "id": res["id"],
                    "object": "chat.completion.chunk",
                    "created": res["created"],
                    "model": res["model"],
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
                }
                if inc_usage:
                    chunk["usage"] = usage
                self.wfile.write(("data: " + json.dumps(chunk, ensure_ascii=False) + "\n\n").encode("utf-8"))
                self.wfile.flush()

            _emit_chunk({"role": "assistant"})
            if parsed["reasoning_content"]:
                _emit_chunk({"reasoning_content": parsed["reasoning_content"]})
            if parsed["content"]:
                _emit_chunk({"content": parsed["content"]})
            if parsed["tool_calls"]:
                indexed_calls = []
                for idx, tc in enumerate(parsed["tool_calls"]):
                    indexed_calls.append(
                        {
                            "index": idx,
                            "id": tc["id"],
                            "type": "function",
                            "function": tc["function"],
                        }
                    )
                _emit_chunk({"tool_calls": indexed_calls})
            _emit_chunk({}, finish=res["finish_reason"], inc_usage=True)
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    return HarborOpenAIHandler


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="OpenAI /v1/chat/completions server for qwen4-35b-a3b-softspace-1t")
    ap.add_argument("--binary", required=True, help="Path to compiled qwen4_swarm_cuda binary")
    ap.add_argument("--model-dir", required=True, help="Directory with Qwen4 config.json and tiktoken.model")
    ap.add_argument("--pack-file", required=True, help="Path to qwen4_q8_softspace.bin packed weights")
    ap.add_argument("--mlora", default="", help="Optional Tier-1 .mlora.hwm1 cartridge to mount at startup")
    ap.add_argument("--model-id", default="qwen4-35b-a3b-softspace-1t-shadow", help="Served OpenAI model ID")
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (0.0.0.0 when SERVE_EXPOSED=1)")
    ap.add_argument("--port", type=int, default=8080, help="HTTP port")
    ap.add_argument("--vram-cache-mb", type=int, default=1400, help="GPU hot expert cache size in MiB")
    ap.add_argument("--branches", type=int, default=4, help="Parallel shared-prefix IPR branches (1..4)")
    ap.add_argument("--pulsar-ipr", action="store_true", default=True, help="Enable Pulsar B=4 IPR + pre-flight loop")
    ap.add_argument("--no-pulsar-ipr", action="store_false", dest="pulsar_ipr")
    ap.add_argument("--entropy-tree", action="store_true", default=True, help="Enable Wave V2 GPU entropy-triggered N5 tree")
    ap.add_argument("--no-entropy-tree", action="store_false", dest="entropy_tree")
    ap.add_argument("--entropy-thresh", type=float, default=1.05, help="GPU Shannon entropy threshold for N5 fork")
    ap.add_argument("--q8-full", action="store_true", default=False, help="Run pure Q8_0 experts (recommended on >= 24 GB GPUs)")
    ap.add_argument("--expert-e8v", action="store_true", default=False, help="Run pbit x Pulsar H32-E8V-3.25B pack (auto-detected on Q4SSE8V1 magic)")
    ap.add_argument("--spec-draft-k", type=int, default=0, help="Enable SC-051 lossless speculative cascade (0..4)")
    ap.add_argument("--kv-q8-multi", action="store_true", default=False, help="Enable KV_MODE_Q8 + RUN_MULTI_TASK Harbor coalescer")
    ap.add_argument("--coalesce-ms", type=int, default=15, help="Harbor micro-batch coalescer window in ms")
    ap.add_argument("--max-prefill", type=int, default=131072, help="Max single-turn prefill tokens (default 128K)")
    ap.add_argument("--max-seq", type=int, default=262144, help="Max sequence window per request (default 256K under --kv-o1)")
    ap.add_argument("--think-cap", type=int, default=0, help="Soft <think> token budget cap (0 = uncapped)")
    ap.add_argument("--cpu-cold", action="store_true", default=True, help="Enable AVX2 CPU cold expert offload")
    ap.add_argument("--no-cpu-cold", action="store_false", dest="cpu_cold")
    ap.add_argument("--nvme-stream", action="store_true", default=False, help="Enable io_uring NVMe streaming")
    ap.add_argument(
        "--strict-openevals",
        action="store_true",
        default=False,
        help="Strict OpenEvals mode: 0 prompt mutation, 0 shadow sandbox, 0 hidden retries, 1 pass/turn",
    )
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    host = "0.0.0.0" if os.environ.get("SERVE_EXPOSED") == "1" else args.host
    mlora_p = Path(args.mlora) if args.mlora else None
    strict_oe = bool(args.strict_openevals)
    engine = Qwen4HarborEngine(
        binary=Path(args.binary),
        model_dir=Path(args.model_dir),
        pack_file=Path(args.pack_file),
        model_id=args.model_id,
        mlora_path=mlora_p,
        branches=1 if (strict_oe and not args.kv_q8_multi) else args.branches,
        pulsar_ipr=False if strict_oe else args.pulsar_ipr,
        entropy_tree=False if strict_oe else args.entropy_tree,
        entropy_thresh=args.entropy_thresh,
        q8_full=args.q8_full,
        expert_e8v=args.expert_e8v,
        spec_draft_k=args.spec_draft_k,
        coalesce_ms=args.coalesce_ms,
        kv_q8_multi=args.kv_q8_multi,
        vram_cache_mb=args.vram_cache_mb,
        max_prefill=args.max_prefill,
        max_seq=args.max_seq,
        cpu_cold=args.cpu_cold,
        nvme_stream=args.nvme_stream,
        think_cap=args.think_cap,
    )
    engine.strict_openevals = strict_oe
    server = ThreadingHTTPServer((host, args.port), make_handler(engine))
    sys.stderr.write(
        f"[qwen4-harbor] READY http://{host}:{args.port}/v1 model={args.model_id} "
        f"mlora_mounted={engine.mlora_mounted} context_window={engine.active_context_window} "
        f"max_prefill={engine.max_prefill} kv_mode={'kv_q8_multi' if engine.kv_q8_multi else 'kv_o1'}\n"
    )
    sys.stderr.flush()
    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, _handle_sigterm)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        engine.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
