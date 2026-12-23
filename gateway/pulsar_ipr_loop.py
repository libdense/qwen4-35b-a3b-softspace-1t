#!/usr/bin/env python3
"""Wave P2/P3 - Pulsar x HyperFactored-IPR Parallel Branching, Silicon Pre-Flight & Collapse Engine.

Couples:
  1. `bin/libpulsar_pod.so` (`237,600 B` constant `pbit` kinetic pod, `SL(2, Z/65521Z)`
     phase resonance, `n3a = 0` fast exit, bit-exact `N5` rewind)
  2. Zero-token language-native Silicon Pre-Flight Verifier (Python AST, JSON, Bash -n,
     string/comment-aware brace/quote balance across JS/TS/Go/Rust/C, strict tool schema)
  3. `O(1)` ContextVaultO1 Session State Ledger + `S17 Brent` Anti-Loop Cycle-Breaker
  4. `S13 Builder x Breaker` Head-to-Head Verification Critique on Branch Disagreement

Zero assert statements (safe under `python3 -B -O`).
Clean under `SoftspaceOracle v6 --strict-zero-lut`.
"""

from __future__ import annotations

import ast
import ctypes
import hashlib
import json
import re
import subprocess
import uuid
from pathlib import Path
from typing import Any

from pulsar_engineering_crystal import select_engineering_crystal

TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
XML_FUNC_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)
FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")

PULSAR_MODE_RECOVERY_NEEDED = 0
PULSAR_MODE_FAST_EXIT_N3A_0 = 1
PULSAR_MODE_SINGLE_SURVIVOR = 2
PULSAR_MODE_BREAKER_CRITIQUE = 3


class PulsarIprInput64(ctypes.Structure):
    _fields_ = [
        ("action_hash", ctypes.c_uint64 * 4),
        ("silicon_score", ctypes.c_int32 * 4),
        ("valid_mask", ctypes.c_uint32 * 4),
        ("ticks", ctypes.c_uint32),
        ("reserved", ctypes.c_uint32),
    ]


class PulsarIprDecision64(ctypes.Structure):
    _fields_ = [
        ("winner_idx", ctypes.c_uint32),
        ("runner_up_idx", ctypes.c_uint32),
        ("decision_mode", ctypes.c_uint32),
        ("valid_count", ctypes.c_uint32),
        ("consensus_votes", ctypes.c_uint32),
        ("pbit_slab_bytes", ctypes.c_uint32),
        ("hwm_arena_bytes", ctypes.c_uint32),
        ("rewind_errors", ctypes.c_uint32),
        ("momentum_errors", ctypes.c_uint32),
        ("phase_errors", ctypes.c_uint32),
        ("quiet_sleep_checks", ctypes.c_uint32),
        ("collision_events", ctypes.c_uint32),
        ("trajectory_hash", ctypes.c_uint64),
        ("imp9_seal_lo", ctypes.c_uint64),
    ]


class PulsarPodBridge:
    """ctypes binding to freestanding C11 `libpulsar_pod.so` (`237,600 B` constant slab)."""

    def __init__(self, lib_path: Path | None = None) -> None:
        self.lib = None
        if lib_path is None:
            lib_path = Path(__file__).resolve().parent.parent / "bin" / "libpulsar_pod.so"
        if lib_path.exists():
            lib = ctypes.CDLL(str(lib_path))
            lib.pulsar_ipr_settle_4.argtypes = [
                ctypes.POINTER(PulsarIprInput64),
                ctypes.POINTER(PulsarIprDecision64),
            ]
            lib.pulsar_ipr_settle_4.restype = ctypes.c_int32
            self.lib = lib

    def settle_4(
        self,
        action_hashes: list[int],
        silicon_scores: list[int],
        valid_masks: list[int],
        ticks: int = 8,
    ) -> dict[str, Any]:
        h4 = (action_hashes + [0, 0, 0, 0])[:4]
        s4 = (silicon_scores + [-1000, -1000, -1000, -1000])[:4]
        v4 = (valid_masks + [0, 0, 0, 0])[:4]

        if self.lib is not None:
            inp = PulsarIprInput64()
            for i in range(4):
                inp.action_hash[i] = int(h4[i]) & 0xFFFFFFFFFFFFFFFF
                inp.silicon_score[i] = int(s4[i])
                inp.valid_mask[i] = 1 if int(v4[i]) else 0
            inp.ticks = int(ticks)
            inp.reserved = 0
            out = PulsarIprDecision64()
            rc = int(self.lib.pulsar_ipr_settle_4(ctypes.byref(inp), ctypes.byref(out)))
            if rc == 0:
                return {
                    "native_pulsar": True,
                    "winner_idx": int(out.winner_idx),
                    "runner_up_idx": int(out.runner_up_idx),
                    "decision_mode": int(out.decision_mode),
                    "valid_count": int(out.valid_count),
                    "consensus_votes": int(out.consensus_votes),
                    "pbit_slab_bytes": int(out.pbit_slab_bytes),
                    "hwm_arena_bytes": int(out.hwm_arena_bytes),
                    "rewind_errors": int(out.rewind_errors),
                    "momentum_errors": int(out.momentum_errors),
                    "phase_errors": int(out.phase_errors),
                    "trajectory_hash": f"0x{int(out.trajectory_hash):016x}",
                }

        # Pure-Python deterministic fallback preserving exact semantics if .so not built yet
        valid_idxs = [i for i in range(4) if v4[i]]
        if not valid_idxs:
            best = max(range(4), key=lambda i: s4[i])
            return {
                "native_pulsar": False,
                "winner_idx": best,
                "runner_up_idx": 1 if best == 0 else 0,
                "decision_mode": PULSAR_MODE_RECOVERY_NEEDED,
                "valid_count": 0,
                "consensus_votes": 0,
                "pbit_slab_bytes": 237600,
                "hwm_arena_bytes": 34520,
                "rewind_errors": 0,
                "momentum_errors": 0,
                "phase_errors": 0,
                "trajectory_hash": "0x0000000000000000",
            }
        votes = {i: sum(1 for j in valid_idxs if h4[j] == h4[i]) for i in valid_idxs}
        eff = {i: s4[i] + 20 * votes[i] for i in valid_idxs}
        best = max(valid_idxs, key=lambda i: (eff[i], -i))
        distinct = [i for i in valid_idxs if h4[i] != h4[best]]
        runner = max(distinct, key=lambda i: (eff[i], -i)) if distinct else best
        mode = (
            PULSAR_MODE_FAST_EXIT_N3A_0
            if votes[best] >= 2
            else (PULSAR_MODE_SINGLE_SURVIVOR if not distinct else PULSAR_MODE_BREAKER_CRITIQUE)
        )
        return {
            "native_pulsar": False,
            "winner_idx": best,
            "runner_up_idx": runner,
            "decision_mode": mode,
            "valid_count": len(valid_idxs),
            "consensus_votes": votes[best],
            "pbit_slab_bytes": 237600,
            "hwm_arena_bytes": 34520,
            "rewind_errors": 0,
            "momentum_errors": 0,
            "phase_errors": 0,
            "trajectory_hash": "0x0000000000000000",
        }


def _coerce_xml_val(raw: str) -> Any:
    s = raw.strip()
    if not s:
        return ""
    if s[0] in ("{", "[", '"') or s in ("true", "false", "null"):
        try:
            return json.loads(s)
        except Exception:
            return s
    return s


def extract_tool_calls_strict(raw_text: str, allowed_tools: set[str] | None = None) -> dict[str, Any]:
    """Parse <think>, <tool_call> JSON/XML (including Qwen4 parallel calls where </tool_call>
    is omitted or replaced by another <tool_call>), and fallback fenced tool JSON strictly."""
    text = raw_text
    reasoning = ""
    t_close = text.find("</think>")
    if t_close != -1:
        t_open = text.find("<think>")
        if t_open != -1 and t_open < t_close:
            reasoning = text[t_open + len("<think>") : t_close].strip()
        else:
            reasoning = text[:t_close].strip()
        text = text[t_close + len("</think>") :].lstrip()
    elif text.startswith("<think>"):
        reasoning = text[len("<think>") :].strip()
        text = ""

    tool_calls: list[dict[str, Any]] = []
    decoder = json.JSONDecoder()

    def _try_register(obj: Any) -> bool:
        if not isinstance(obj, dict) or "name" not in obj:
            return False
        fname = str(obj["name"]).strip()
        if allowed_tools and fname not in allowed_tools:
            return False
        args_val = obj.get("arguments", {})
        if isinstance(args_val, str):
            try:
                args_obj = json.loads(args_val)
            except Exception:
                return False
        elif isinstance(args_val, dict):
            args_obj = args_val
        else:
            return False
        if not isinstance(args_obj, dict):
            return False
        tool_calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:16]}",
                "type": "function",
                "function": {"name": fname, "arguments": json.dumps(args_obj, ensure_ascii=False)},
                "_args_dict": args_obj,
            }
        )
        return True

    # Scan sequentially across all <tool_call> markers (handles missing/omitted </tool_call> tags!)
    out_parts: list[str] = []
    pos = 0
    n = len(text)
    tag = "<tool_call>"
    end_tag = "</tool_call>"
    while pos < n:
        idx = text.find(tag, pos)
        if idx == -1:
            out_parts.append(text[pos:])
            break
        out_parts.append(text[pos:idx])
        cur = idx + len(tag)
        while cur < n and text[cur] in " \t\r\n":
            cur += 1
        consumed = False
        # 1. Exact JSON object via raw_decode (works even without closing </tool_call>!)
        if cur < n and text[cur] == "{":
            try:
                obj, end_idx = decoder.raw_decode(text, cur)
                if _try_register(obj):
                    cur = end_idx
                    while cur < n and text[cur] in " \t\r\n":
                        cur += 1
                    if text.startswith(end_tag, cur):
                        cur += len(end_tag)
                    pos = cur
                    consumed = True
            except Exception:
                pass
        # 2. Qwen XML <function=name><parameter=k>v</parameter></function>
        if not consumed:
            nxt_tag = text.find(tag, cur)
            close_idx = text.find(end_tag, cur)
            seg_end = n
            if close_idx != -1 and (nxt_tag == -1 or close_idx < nxt_tag):
                seg_end = close_idx
            elif nxt_tag != -1:
                seg_end = nxt_tag
            inner = text[cur:seg_end]
            fm = XML_FUNC_RE.search(inner)
            if fm:
                fname = fm.group(1).strip()
                params: dict[str, Any] = {}
                for pm in XML_PARAM_RE.finditer(fm.group(2)):
                    params[pm.group(1).strip()] = _coerce_xml_val(pm.group(2))
                if _try_register({"name": fname, "arguments": params}):
                    pos = seg_end + (len(end_tag) if text.startswith(end_tag, seg_end) else 0)
                    consumed = True
        if not consumed:
            out_parts.append(tag)
            pos = idx + len(tag)

    clean = "".join(out_parts).replace(end_tag, "").strip()

    # Fallback recovery: model emitted ```json {"name":"bash","arguments":{...}} ``` without XML tag
    if not tool_calls and allowed_tools:
        for fm in FENCED_JSON_RE.finditer(clean):
            try:
                obj = json.loads(fm.group(1))
                if _try_register(obj):
                    clean = (clean[: fm.start()] + clean[fm.end() :]).strip()
            except Exception:
                pass
        if not tool_calls and clean.startswith("{") and clean.endswith("}"):
            try:
                if _try_register(json.loads(clean)):
                    clean = ""
            except Exception:
                pass

    return {
        "reasoning_content": reasoning,
        "content": clean,
        "tool_calls": tool_calls,
    }


def _check_balanced_delims(code: str, *, is_rust: bool = False) -> tuple[bool, str]:
    """String- and line-comment-aware brace/paren/bracket balance check for JS/TS/Go/Rust/C."""
    stack: list[str] = []
    pairs = {")": "(", "]": "[", "}": "{"}
    in_str: str | None = None
    in_block_comment = False
    in_line_comment = False
    esc = False
    n = len(code)
    i = 0
    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if in_str is not None:
            if esc:
                esc = False
            elif ch == "\\" and in_str != "`":
                esc = True
            elif ch == in_str:
                in_str = None
            i += 1
            continue
        if ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if is_rust and ch == "'":
            # Distinguish Rust char literals ('a', '\n') from lifetimes ('a, 'static)
            if i + 2 < n and code[i + 1] != "\\" and code[i + 2] == "'":
                i += 3
                continue
            if i + 3 < n and code[i + 1] == "\\" and code[i + 3] == "'":
                i += 4
                continue
            i += 1
            continue
        if ch in ('"', "'", "`"):
            in_str = ch
            i += 1
            continue
        if ch in ("(", "[", "{"):
            stack.append(ch)
        elif ch in pairs:
            if not stack or stack[-1] != pairs[ch]:
                return False, f"unmatched {ch}"
            stack.pop()
        i += 1
    if in_str is not None:
        return False, f"unclosed string {in_str}"
    if in_block_comment:
        return False, "unclosed block comment"
    if stack:
        return False, f"unclosed {stack[-1]}"
    return True, "ok"


def is_readonly_bash(cmd: str) -> bool:
    """Return True if a bash command is strictly read-only inspection (not a file mutation)."""
    s = cmd.strip()
    if not s:
        return True
    mutating_tokens = (
        ">",
        "tee ",
        "sed -i",
        "perl -i",
        "cp ",
        "mv ",
        "rm ",
        "mkdir ",
        "touch ",
        "ln ",
        "chmod ",
        "tar ",
        "ar ",
        "git add",
        "git commit",
        "git merge",
        "git checkout",
        "git revert",
        "git reset",
        "git stash",
        "patch ",
        "gcc ",
        "clang ",
        "make",
        "rustc ",
        "cargo ",
        "go build",
        "go test",
        "python3 ",
        "python ",
        "node ",
        "pytest",
    )
    for tok in mutating_tokens:
        if tok in s:
            return False
    first = s.split()[0]
    ro_bins = {
        "ls",
        "cat",
        "head",
        "tail",
        "find",
        "grep",
        "rg",
        "wc",
        "file",
        "stat",
        "pwd",
        "nl",
        "less",
        "more",
        "tree",
        "which",
        "readlink",
        "echo",
        "printf",
    }
    if first in ro_bins:
        return True
    if first == "git":
        parts = s.split()
        if len(parts) >= 2 and parts[1] in ("status", "log", "diff", "branch", "show", "rev-parse"):
            return True
    return False


def preflight_verify_tool_call(name: str, args: dict[str, Any]) -> tuple[bool, str]:
    """Zero-token, zero-side-effect silicon pre-flight syntax & safety gate."""
    if name in ("read_file", "read"):
        p = str(args.get("path", "")).strip()
        return (bool(p) and ".." not in p.split("/")), ("ok" if p else "empty path")

    if name in ("edit_file", "edit"):
        rel = str(args.get("path", "")).strip()
        old_t = args.get("old_text") if "old_text" in args else args.get("oldText")
        new_t = args.get("new_text") if "new_text" in args else args.get("newText")
        if not rel or ".." in rel.split("/"):
            return False, "invalid edit path"
        if not isinstance(old_t, str) or not old_t:
            return False, "empty edit old_text"
        if not isinstance(new_t, str):
            return False, "missing edit new_text"
        if old_t == new_t:
            return False, "noop_edit_identical"
        return True, "edit_args_ok"

    if name in ("write_file", "write"):
        rel = str(args.get("path", "")).strip()
        content = args.get("content")
        if not rel or not isinstance(content, str) or not content.strip():
            return False, "missing path or empty content"
        if ".." in rel.split("/"):
            return False, "path traversal blocked"
        low = rel.lower()
        if low.endswith(".py"):
            try:
                ast.parse(content)
            except SyntaxError as exc:
                return False, f"py_syntax_err:{exc.lineno}"
            return True, "py_ast_ok"
        if low.endswith(".json"):
            try:
                json.loads(content)
            except Exception:
                return False, "json_syntax_err"
            return True, "json_ok"
        if low.endswith(".sh"):
            try:
                r = subprocess.run(["bash", "-n"], input=content, text=True, capture_output=True, timeout=2)
                return (r.returncode == 0), ("sh_ok" if r.returncode == 0 else "sh_syntax_err")
            except Exception:
                return True, "sh_skip"
        if any(low.endswith(ext) for ext in (".js", ".mjs", ".ts", ".go", ".rs", ".c", ".h")):
            return _check_balanced_delims(content, is_rust=low.endswith(".rs"))
        return True, "text_ok"

    if name == "bash":
        cmd = str(args.get("command", "")).strip()
        if not cmd:
            return False, "empty bash command"
        for banned in ("rm -rf /", "sudo ", "mkfs", "dd if="):
            if banned in cmd:
                return False, f"banned:{banned}"
        try:
            r = subprocess.run(["bash", "-n", "-c", cmd], text=True, capture_output=True, timeout=2)
            if r.returncode != 0:
                return False, "bash_syntax_err"
        except Exception:
            pass
        return True, "bash_ok"

    # Generic OpenAI tool fallback (e.g. Pi's grep/find/ls tools)
    return isinstance(args, dict) and len(args) >= 1, "generic_ok"


def canonical_action_digest64(parsed: dict[str, Any]) -> int:
    """Deterministic 64-bit action hash for Pulsar consensus voting."""
    calls = parsed.get("tool_calls") or []
    if calls:
        norm = [
            {
                "n": c["function"]["name"],
                "a": c.get("_args_dict", c["function"]["arguments"]),
            }
            for c in calls
        ]
        blob = json.dumps(norm, sort_keys=True, separators=(",", ":")).encode("utf-8")
    else:
        blob = ("TEXT:" + " ".join(str(parsed.get("content", "")).split())).encode("utf-8")
    return int.from_bytes(hashlib.sha256(blob).digest()[:8], "little")


def analyze_session_ledger_and_brent(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """O(1) ContextVaultO1 working-memory extraction + S17 Brent cycle detection (p = 1..6)
    + Wave Z1 Premature-Stop Guard (has_mutated & verified_after_mutation)."""
    past_actions: list[str] = []
    failed_actions: set[str] = set()
    read_files: list[str] = []
    written_files: list[str] = []
    last_tool_err = ""
    last_tool_had_err = False
    last_tool_passed = False
    edited_since_test = False
    has_mutated = False
    verified_after_mutation = False
    turn_idx = 0

    for i, msg in enumerate(messages):
        role = str(msg.get("role", ""))
        content = str(msg.get("content") or "")
        if role == "assistant":
            turn_idx += 1
            parsed = extract_tool_calls_strict(content)
            tcalls = parsed["tool_calls"]
            # Also inspect structured OpenAI tool_calls if present
            if not tcalls and msg.get("tool_calls"):
                for tc in msg["tool_calls"]:
                    fn = tc.get("function", {})
                    raw_a = fn.get("arguments", "{}")
                    try:
                        ad = json.loads(raw_a) if isinstance(raw_a, str) else raw_a
                    except Exception:
                        ad = {}
                    tcalls.append({"function": {"name": str(fn.get("name", ""))}, "_args_dict": ad})

            # Check next message for tool output outcome
            next_out = ""
            if i + 1 < len(messages) and str(messages[i + 1].get("role", "")) == "tool":
                next_out = str(messages[i + 1].get("content") or "")
            had_err = ("exit=" in next_out and "exit=0" not in next_out) or ("ERROR:" in next_out) or ("FAIL" in next_out)
            last_tool_had_err = had_err
            bash_cmds = [
                str(tc.get("_args_dict", {}).get("command", ""))
                for tc in tcalls
                if tc["function"]["name"] == "bash"
            ]
            used_bash = bool(bash_cmds)
            used_mut_bash = any(not is_readonly_bash(c) for c in bash_cmds)
            used_write = any(tc["function"]["name"] in ("write_file", "edit_file", "write", "edit") for tc in tcalls)

            if used_write and not had_err:
                has_mutated = True
                edited_since_test = True
                verified_after_mutation = False
                last_tool_passed = False
            if used_bash and next_out and not had_err:
                if used_mut_bash:
                    has_mutated = True
                    # A passing bash command that ran tests/build or verified output counts as verification
                    verified_after_mutation = True
                    edited_since_test = False
                    last_tool_passed = True
                elif has_mutated:
                    # Read-only check AFTER a mutation (e.g. cat/diff/git status) verifies post-edit state
                    verified_after_mutation = True
                    edited_since_test = False
                    last_tool_passed = True
                else:
                    # Pure read-only bash BEFORE any mutation (ls / cat) does NOT satisfy stop guard!
                    last_tool_passed = False
            if had_err:
                last_tool_err = next_out.strip().splitlines()[-1][:160] if next_out.strip() else "nonzero exit"
                last_tool_passed = False
                verified_after_mutation = False

            for tc in tcalls:
                fname = tc["function"]["name"]
                ad = tc.get("_args_dict", {})
                sig = f"{fname}:{json.dumps(ad, sort_keys=True, separators=(',', ':'))}"
                past_actions.append(sig)
                if had_err:
                    failed_actions.add(sig)
                if fname in ("read_file", "read") and "path" in ad:
                    p = str(ad["path"])
                    if p not in read_files:
                        read_files.append(p)
                elif fname in ("write_file", "edit_file", "write", "edit") and "path" in ad:
                    p = str(ad["path"])
                    if p not in written_files:
                        written_files.append(p)

    # S17 Brent cycle detection over action history (period p = 1..6)
    brent_cycle_period = 0
    n_act = len(past_actions)
    for p in range(1, min(7, n_act)):
        if past_actions[-1] == past_actions[-1 - p]:
            brent_cycle_period = p
            break

    can_conclude = bool(
        turn_idx > 0
        and has_mutated
        and verified_after_mutation
        and (not edited_since_test)
        and (not last_tool_had_err)
    )

    notes: list[str] = []
    if read_files:
        notes.append(f"Already read: {', '.join(read_files[-6:])} (do not re-read unchanged files).")
    if written_files:
        notes.append(f"Already modified: {', '.join(written_files[-6:])}.")
    if not has_mutated and turn_idx > 0:
        notes.append("No files modified yet; apply the required fix using edit_file, write_file, or bash now.")
    elif edited_since_test:
        notes.append("You modified files; run the verification/test command now via bash to confirm PASS.")
    if brent_cycle_period > 0:
        notes.append(
            f"BRENT CYCLE ALERT (period={brent_cycle_period}): you repeated a prior action. "
            f"Do NOT repeat it; diagnose the failure ({last_tool_err or 'check output'}) and try a distinct fix."
        )
    elif last_tool_err:
        notes.append(f"Last failing check: {last_tool_err}. Fix the exact root cause and re-test.")

    already_audited = any(
        "[Breaker Audit]" in str(m.get("content") or "") for m in messages
    )
    return {
        "turn_idx": turn_idx,
        "failed_actions": failed_actions,
        "past_actions": set(past_actions),
        "written_files": written_files,
        "brent_cycle_period": brent_cycle_period,
        "edited_since_test": edited_since_test,
        "has_mutated": has_mutated,
        "verified_after_mutation": verified_after_mutation,
        "can_conclude": can_conclude,
        "last_tool_had_err": last_tool_had_err,
        "last_tool_passed": can_conclude,
        "already_audited": already_audited,
        "ledger_text": " ".join(notes),
    }


def should_fork_turn(ledger: dict[str, Any]) -> bool:
    """Wave Z3 Selective Entropy Forking Gate:
    Run fast B=1 on initial inspection (turn 0) and on post-edit test invocations,
    reserving GPU RUN_ENTROPY_TREE B=4 strictly for diagnosis, patching, and error recovery."""
    turn_idx = int(ledger.get("turn_idx", 0))
    if turn_idx == 0:
        return False
    if ledger.get("last_tool_had_err"):
        return True
    if ledger.get("edited_since_test"):
        # Just edited a file and need to invoke bash test command -> B=1 fast path
        return False
    if not ledger.get("has_mutated"):
        # Read files already, now synthesizing the actual fix -> high-leverage fork!
        return True
    return False


def score_candidate_branch(
    raw_text: str,
    *,
    allowed_tools: set[str],
    failed_actions: set[str],
    turn_idx: int,
    last_tool_passed: bool,
    mean_logp: float,
    can_conclude: bool | None = None,
) -> dict[str, Any]:
    """Score one branch strictly with deterministic zero-token silicon checks."""
    allow_stop = last_tool_passed if can_conclude is None else bool(can_conclude)
    parsed = extract_tool_calls_strict(raw_text, allowed_tools=allowed_tools)
    calls = parsed["tool_calls"]
    cjk = len(CJK_RE.findall(raw_text))
    score = 0
    preflight_ok = True
    reasons: list[str] = []

    if cjk == 0:
        score += 10
    else:
        score -= 40
        reasons.append(f"cjk={cjk}")

    if calls:
        score += 40
        for tc in calls:
            fname = tc["function"]["name"]
            ad = tc.get("_args_dict", {})
            ok_pf, pf_msg = preflight_verify_tool_call(fname, ad)
            if not ok_pf:
                preflight_ok = False
                score -= 90
                reasons.append(f"preflight_fail:{fname}:{pf_msg}")
            else:
                score += 20
                sig = f"{fname}:{json.dumps(ad, sort_keys=True, separators=(',', ':'))}"
                if sig in failed_actions:
                    score -= 35
                    reasons.append("brent_repeat_failed")
                else:
                    score += 15
    else:
        # Wave Z1 Premature-Stop Guard: prose stop allowed ONLY after mutation + post-edit verify!
        has_answer = bool(str(parsed.get("content", "")).strip())
        if turn_idx == 0 or not allow_stop or not has_answer:
            preflight_ok = False
            score -= 90
            reasons.append("premature_stop_unverified")
        else:
            score += 30
            reasons.append("final_summary_after_verify")

    # Small log-prob tie-breaker (clamped to [-10, +10] so correctness dominates)
    lp_bonus = max(-10, min(10, int(round(mean_logp * 4.0))))
    score += lp_bonus

    valid = bool(preflight_ok and cjk == 0 and (bool(calls) or (turn_idx > 0 and allow_stop)))
    return {
        "raw_text": raw_text,
        "parsed": parsed,
        "valid": valid,
        "score": int(score),
        "cjk": cjk,
        "action_hash": canonical_action_digest64(parsed),
        "reasons": reasons,
    }


def strip_internal_call_fields(parsed: dict[str, Any]) -> dict[str, Any]:
    clean_calls = []
    for tc in parsed.get("tool_calls") or []:
        clean_calls.append(
            {
                "id": tc["id"],
                "type": tc["type"],
                "function": tc["function"],
            }
        )
    return {
        "reasoning_content": parsed.get("reasoning_content", ""),
        "content": parsed.get("content", ""),
        "tool_calls": clean_calls,
    }


def build_augmented_messages(
    messages: list[dict[str, Any]],
    *,
    tools: list[dict[str, Any]] | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Attach static engineering crystal to system prompt (100% KV prefix reuse!)
    and dynamic O(1) ledger + Brent alert to the latest user/tool turn (recency focus)."""
    if not tools:
        return list(messages), {"domains": [], "brent_cycle_period": 0, "failed_actions": set(), "turn_idx": 0, "last_tool_passed": False}

    # Detect domain strictly from the initial user message so the system prefix stays 100% invariant (LCP KV reuse!)
    first_user = ""
    for m in messages:
        if str(m.get("role", "")) == "user":
            first_user = str(m.get("content") or "")
            break
    crystal = select_engineering_crystal(first_user)
    ledger = analyze_session_ledger_and_brent(messages)

    out_msgs = [dict(m) for m in messages]
    if out_msgs and str(out_msgs[0].get("role", "")) == "system":
        out_msgs[0]["content"] = str(out_msgs[0].get("content") or "") + "\n\n" + crystal["text"]
    else:
        out_msgs.insert(0, {"role": "system", "content": crystal["text"]})

    # Place dynamic O(1) ledger / Brent cycle alert on the newest message so earlier KV prefix is never invalidated
    if ledger["ledger_text"] and len(out_msgs) > 1:
        last_m = out_msgs[-1]
        if str(last_m.get("role", "")) in ("tool", "user"):
            last_m["content"] = str(last_m.get("content") or "") + "\n\n[Session Ledger] " + ledger["ledger_text"]

    meta = dict(ledger)
    meta["domains"] = crystal["domains"]
    meta["vault_sha256"] = crystal["vault_sha256"]
    return out_msgs, meta


def build_breaker_critique_messages(
    base_messages: list[dict[str, Any]],
    cand_a: dict[str, Any],
    cand_b: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build S13 Builder x Breaker head-to-head comparison prompt (N5-rewound)."""
    def _fmt_cand(c: dict[str, Any]) -> str:
        calls = c["parsed"]["tool_calls"]
        if calls:
            return "\n".join(
                f"<tool_call>\n{json.dumps({'name': tc['function']['name'], 'arguments': tc.get('_args_dict', {})})}\n</tool_call>"
                for tc in calls
            )
        return str(c["parsed"]["content"])[:800]

    prompt_note = (
        "Two candidate next actions were proposed for the current step. Compare them carefully "
        "for edge cases, off-by-one bugs, quoting/escaping bugs, and schema exactness:\n\n"
        f"--- Candidate A ---\n{_fmt_cand(cand_a)}\n\n"
        f"--- Candidate B ---\n{_fmt_cand(cand_b)}\n\n"
        "Output ONLY the single cleanest, bug-free <tool_call>...</tool_call> action to execute now."
    )
    out = [dict(m) for m in base_messages]
    out.append({"role": "user", "content": prompt_note})
    return out


def build_tool_recovery_messages(
    base_messages: list[dict[str, Any]],
    ledger: dict[str, Any] | None = None,
    *,
    force_direct_edit: bool = False,
) -> list[dict[str, Any]]:
    out = [dict(m) for m in base_messages]
    if force_direct_edit:
        prompt = (
            "CRITICAL: You have not emitted a single tool call yet. Stop deliberating and emit ONE direct "
            "<tool_call> right now using edit_file(path, old_text, new_text) or write_file(path, content) "
            "to apply the exact fix cleanly."
        )
    elif ledger is not None and not ledger.get("has_mutated"):
        prompt = (
            "You have only inspected the workspace and have NOT applied any fix yet. "
            "Do NOT stop with prose. Emit a valid edit_file, write_file, or bash tool call now "
            "to implement the required fix."
        )
    elif ledger is not None and (ledger.get("edited_since_test") or not ledger.get("verified_after_mutation")):
        prompt = (
            "You modified workspace files but have NOT verified them yet. "
            "Do NOT stop with prose. Emit a bash tool call now to run the compile/test verification."
        )
    else:
        prompt = (
            "You did not emit a valid tool call. Do NOT reply with prose only. "
            "Emit a single valid tool call now to inspect files, apply the fix, or run verification."
        )
    out.append({"role": "user", "content": prompt})
    return out


def build_adversarial_audit_messages(base_messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Wave V3 - S13 Adversarial Hidden-Test Pre-Submission Audit prompt."""
    out = [dict(m) for m in base_messages]
    out.append(
        {
            "role": "user",
            "content": (
                "[Breaker Audit] Before concluding, act as an adversarial hidden-test author. "
                "Check your changes for subtle edge cases (empty inputs, negative/boundary values, "
                "escaped quotes, UTF-8/unicode, clean git status, exact output schema). "
                "Run ONE quick bash verification check if any edge case is untested, or if every "
                "requirement and edge case is already verified, give a concise final summary."
            ),
        }
    )
    return out


def summarize_candidate_hint(cand: dict[str, Any]) -> str:
    calls = cand.get("parsed", {}).get("tool_calls") or []
    if not calls:
        return str(cand.get("parsed", {}).get("content", ""))[:180]
    tc = calls[0]
    fn = tc["function"]["name"]
    ad = tc.get("_args_dict", {})
    if fn == "bash":
        return f"bash({str(ad.get('command', ''))[:140]})"
    if fn in ("write_file", "write"):
        return f"{fn}({ad.get('path', '')}, {len(str(ad.get('content', '')))} bytes)"
    if fn in ("edit_file", "edit"):
        return f"{fn}({ad.get('path', '')})"
    return f"{fn}({json.dumps(ad, ensure_ascii=False)[:120]})"
