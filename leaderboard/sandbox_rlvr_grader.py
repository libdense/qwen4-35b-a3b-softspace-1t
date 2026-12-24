#!/usr/bin/env python3
"""Wave LB2 - Deterministic Isolated Sandbox Grader & Pi 1.10.0-Style Tool Executor.

Executes coding-agent tool calls (`bash`, `read_file`, `write_file`, `edit_file`)
inside an isolated temporary workspace per task, enforces strict path confinement
and command timeouts, parses Qwen4 `<tool_call>` JSON/XML outputs, and grades
strictly by running the hidden deterministic unit test / verification command.

Zero assert statements (safe under `python3 -B -O`).
Clean under `SoftspaceOracle v6 --strict-zero-lut`.
"""

from __future__ import annotations

import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from build_disjoint_agent_pool import materialize_task, run_verify

TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
XML_FUNC_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
XML_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")

PI_AGENT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Run a bash command inside the task workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {"command": {"type": "string", "description": "Shell command"}},
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string", "description": "Relative file path"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write full content to a relative file path inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "content": {"type": "string", "description": "File content"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Surgically replace an exact substring in an existing file inside the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path"},
                    "old_text": {"type": "string", "description": "Exact existing text to replace"},
                    "new_text": {"type": "string", "description": "Replacement text"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
]

AGENT_SYSTEM_PROMPT = (
    "You are a precise software engineering and Linux terminal agent running in an isolated workspace. "
    "Respond strictly in English. Keep any <think> reasoning brief and focused, then invoke tools. "
    "Inspect files using read_file or bash, apply surgical fixes with edit_file (or write_file/bash), "
    "and run verification tests via bash before concluding. "
    "Always emit valid <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call> JSON when invoking tools."
)


def count_cjk(text: str) -> int:
    return len(CJK_RE.findall(text))


def _safe_resolve(workdir: Path, rel: str) -> Path | None:
    try:
        base = workdir.resolve()
        target = (base / rel).resolve()
        if target == base or base in target.parents:
            return target
    except Exception:
        return None
    return None


def parse_tool_calls(text: str) -> list[dict[str, Any]]:
    """Parse <tool_call> JSON/XML including parallel calls where </tool_call> is omitted."""
    calls: list[dict[str, Any]] = []
    decoder = json.JSONDecoder()
    tag = "<tool_call>"
    end_tag = "</tool_call>"
    pos = 0
    n = len(text)
    while pos < n:
        idx = text.find(tag, pos)
        if idx == -1:
            break
        cur = idx + len(tag)
        while cur < n and text[cur] in " \t\r\n":
            cur += 1
        consumed = False
        if cur < n and text[cur] == "{":
            try:
                obj, end_idx = decoder.raw_decode(text, cur)
                if isinstance(obj, dict) and "name" in obj:
                    args = obj.get("arguments", {})
                    if isinstance(args, str):
                        try:
                            args = json.loads(args)
                        except Exception:
                            args = {}
                    if isinstance(args, dict):
                        calls.append({"name": str(obj["name"]), "arguments": args})
                    cur = end_idx
                    while cur < n and text[cur] in " \t\r\n":
                        cur += 1
                    if text.startswith(end_tag, cur):
                        cur += len(end_tag)
                    pos = cur
                    consumed = True
            except Exception:
                pass
        if not consumed:
            nxt = text.find(tag, cur)
            cls = text.find(end_tag, cur)
            seg_end = n
            if cls != -1 and (nxt == -1 or cls < nxt):
                seg_end = cls
            elif nxt != -1:
                seg_end = nxt
            inner = text[cur:seg_end]
            fm = XML_FUNC_RE.search(inner)
            if fm:
                params: dict[str, Any] = {}
                for pm in XML_PARAM_RE.finditer(fm.group(2)):
                    params[pm.group(1).strip()] = pm.group(2).strip()
                calls.append({"name": fm.group(1).strip(), "arguments": params})
            pos = seg_end + (len(end_tag) if text.startswith(end_tag, seg_end) else 0)
    return calls


def execute_sandbox_tool(workdir: Path, name: str, arguments: dict[str, Any]) -> tuple[bool, str]:
    """Execute one sandboxed Pi-style tool call cleanly without host escape."""
    if name == "read_file":
        rel = str(arguments.get("path", "")).strip()
        p = _safe_resolve(workdir, rel)
        if p is None or not p.exists() or not p.is_file():
            return False, f"ERROR: file not found: {rel}"
        txt = p.read_text(encoding="utf-8", errors="replace")
        return True, txt[:8000]

    if name in ("write_file", "write"):
        rel = str(arguments.get("path", "")).strip()
        content = str(arguments.get("content", ""))
        p = _safe_resolve(workdir, rel)
        if not rel or p is None or p.is_dir():
            return False, f"ERROR: invalid path: {rel}"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return True, f"Wrote {len(content)} bytes to {rel}"

    if name in ("edit_file", "edit"):
        rel = str(arguments.get("path", "")).strip()
        old_t = arguments.get("old_text") if "old_text" in arguments else arguments.get("oldText")
        new_t = arguments.get("new_text") if "new_text" in arguments else arguments.get("newText")
        p = _safe_resolve(workdir, rel)
        if p is None or not p.exists() or not p.is_file():
            return False, f"ERROR: file not found: {rel}"
        if not isinstance(old_t, str) or not old_t or not isinstance(new_t, str):
            return False, "ERROR: edit_file requires non-empty old_text and string new_text"
        cur_txt = p.read_text(encoding="utf-8", errors="replace")
        cnt = cur_txt.count(old_t)
        if cnt == 0:
            return False, f"ERROR: old_text not found in {rel}"
        updated = cur_txt.replace(old_t, new_t, 1)
        p.write_text(updated, encoding="utf-8")
        return True, f"Edited {rel} ({len(cur_txt)} -> {len(updated)} bytes)"

    if name == "bash":
        cmd = str(arguments.get("command", "")).strip()
        if not cmd:
            return False, "ERROR: empty command"
        # Reject host-escape attempts
        for banned in ("rm -rf /", "sudo ", "chmod 777 /", "mkfs", "dd if="):
            if banned in cmd:
                return False, f"ERROR: disallowed command pattern: {banned}"
        try:
            r = subprocess.run(
                ["bash", "-c", cmd],
                cwd=workdir,
                capture_output=True,
                text=True,
                timeout=15,
            )
            out = (r.stdout + r.stderr).strip()
            return r.returncode == 0, f"exit={r.returncode}\n{out[:4000]}"
        except subprocess.TimeoutExpired:
            return False, "ERROR: command timed out (15s)"

    return False, f"ERROR: unknown tool {name}"


def build_task_initial_context(task: dict[str, Any], *, inline_max_bytes: int = 6144) -> str:
    """Compact workspace overview matching Pi 1.10.0 initial prompt.
    Wave S4: Coalesce small visible workspace files (<= 6 KiB total) on Turn 0 so the agent
    can diagnose and patch immediately without wasting 1-2 serial read_file turns."""
    files_map = task.get("files") or {}
    file_list = sorted(files_map.keys())
    listing = ", ".join(file_list) if file_list else "(check workspace with bash `ls -la`)"
    parts = [
        f"Task ID: {task['id']}",
        f"Workspace files: {listing}",
        "",
        f"Objective:\n{task['prompt']}",
    ]
    if inline_max_bytes > 0 and files_map:
        total_b = sum(len(str(v)) for v in files_map.values())
        if 0 < total_b <= inline_max_bytes:
            parts.append("\nWorkspace file contents (already loaded; no need to call read_file on these):")
            for fname in file_list:
                body = str(files_map[fname])
                parts.append(f"--- {fname} ---\n{body.rstrip()}\n--- end {fname} ---")
    return "\n".join(parts) + "\n"


def grade_single_episode(
    task: dict[str, Any],
    step_fn: Any,
    *,
    max_turns: int = 5,
) -> dict[str, Any]:
    """Run a full multi-turn agentic episode in a fresh sandbox and return deterministic reward."""
    with tempfile.TemporaryDirectory(prefix=f"rlvr_{task['id']}_") as td:
        wd = Path(td)
        materialize_task(task, wd)

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": build_task_initial_context(task)},
        ]

        total_tool_calls = 0
        valid_tool_calls = 0
        total_cjk = 0
        turns_used = 0
        trace_texts: list[str] = []

        for turn in range(max_turns):
            turns_used = turn + 1
            raw_reply = str(step_fn(messages, PI_AGENT_TOOLS))
            trace_texts.append(raw_reply)
            total_cjk += count_cjk(raw_reply)
            calls = parse_tool_calls(raw_reply)

            if not calls:
                messages.append({"role": "assistant", "content": raw_reply})
                break

            messages.append({"role": "assistant", "content": raw_reply})
            tool_outputs: list[str] = []
            for call in calls[:4]:
                total_tool_calls += 1
                ok_exec, out_txt = execute_sandbox_tool(wd, call["name"], call["arguments"])
                if ok_exec:
                    valid_tool_calls += 1
                tool_outputs.append(f"[{call['name']}] {out_txt}")
            messages.append({"role": "tool", "content": "\n\n".join(tool_outputs)})

        verified, verify_msg = run_verify(task, wd)
        reward = 1.0 if (verified and total_cjk == 0) else (0.75 if verified else 0.0)
        return {
            "task_id": task["id"],
            "category": task["category"],
            "language": task["language"],
            "split": task["split"],
            "passed": verified,
            "reward": reward,
            "turns_used": turns_used,
            "total_tool_calls": total_tool_calls,
            "valid_tool_calls": valid_tool_calls,
            "cjk_leaks": total_cjk,
            "verify_msg": verify_msg,
            "messages": messages,
            "trace_texts": trace_texts,
        }
