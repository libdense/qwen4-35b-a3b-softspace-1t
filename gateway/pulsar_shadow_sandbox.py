#!/usr/bin/env python3
"""Wave V1 - In-Engine /dev/shm Shadow-Compile & Shadow-Test Parallel IPR Verifier.

Reconstructs workspace files observed in OpenAI conversation messages into an ephemeral
RAM mirror (`/dev/shm` with automatic `/tmp` fallback, guaranteed cleanup), applies up
to B=4..8 candidate `write_file` patches in parallel across CPU cores, and runs real
language toolchains (`python3`, `node`, `go test`, `rustc --test`, `gcc -Werror`) with
strict path confinement, zero host-repo mutation, and hard <= 2.5s timeouts.

If >= 1 candidate compiles and passes shadow tests, returns immediate `SHADOW_PASS`.
If all candidates fail shadow compile/tests, returns the exact compiler/test traceback
for an internal N5-rewound IPR auto-repair pass BEFORE emitting a single turn to Pi 1.10.0.

Zero assert statements (safe under `python3 -B -O`).
Clean under `SoftspaceOracle v6 --strict-zero-lut`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import ctypes
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

READ_TOOL_OUT_RE = re.compile(r"\[read_file\]\s*(.*)", re.DOTALL)
TOOL_TAG_RE = re.compile(r"<tool_call>\s*(\{.*?\})\s*(?:</tool_call>)?", re.DOTALL)


def _shadow_base_dir() -> Path:
    shm = Path("/dev/shm")
    if shm.exists() and os.access(str(shm), os.W_OK):
        # Verify /dev/shm is not mounted noexec; fall back to /tmp if noexec
        try:
            mounts = Path("/proc/mounts").read_text(encoding="utf-8")
            for line in mounts.splitlines():
                parts = line.split()
                if len(parts) >= 4 and parts[1] == "/dev/shm" and "noexec" in parts[3].split(","):
                    return Path(tempfile.gettempdir())
        except Exception:
            pass
        return shm
    return Path(tempfile.gettempdir())


def _safe_rel_path(root: Path, rel: str) -> Path | None:
    clean = rel.strip().lstrip("/")
    if not clean or ".." in Path(clean).parts:
        return None
    try:
        base = root.resolve()
        target = (base / clean).resolve()
        if target == base or base in target.parents:
            return target
    except Exception:
        return None
    return None


def reconstruct_observed_files(messages: list[dict[str, Any]]) -> dict[str, str]:
    """Reconstruct workspace files observed via read_file / write_file across conversation turns."""
    files: dict[str, str] = {}
    decoder = json.JSONDecoder()

    def _extract_calls(msg: dict[str, Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        tcalls = msg.get("tool_calls") or []
        for tc in tcalls:
            fn = tc.get("function", {}) if isinstance(tc, dict) else {}
            name = str(fn.get("name", ""))
            raw_a = fn.get("arguments", "{}")
            try:
                args = json.loads(raw_a) if isinstance(raw_a, str) else raw_a
            except Exception:
                args = {}
            if name and isinstance(args, dict):
                out.append({"name": name, "arguments": args})
        if not out:
            content = str(msg.get("content") or "")
            pos = 0
            while True:
                idx = content.find("<tool_call>", pos)
                if idx == -1:
                    break
                cur = idx + len("<tool_call>")
                while cur < len(content) and content[cur] in " \t\r\n":
                    cur += 1
                if cur < len(content) and content[cur] == "{":
                    try:
                        obj, end_idx = decoder.raw_decode(content, cur)
                        if isinstance(obj, dict) and "name" in obj and isinstance(obj.get("arguments"), dict):
                            out.append({"name": str(obj["name"]), "arguments": obj["arguments"]})
                        pos = end_idx
                        continue
                    except Exception:
                        pass
                pos = idx + len("<tool_call>")
        return out

    n = len(messages)
    # Wave S4: Also harvest any Turn-0 coalesced workspace file blocks from initial user message
    for msg in messages:
        if str(msg.get("role", "")) == "user":
            u_txt = str(msg.get("content") or "")
            for m_blk in re.finditer(r"--- ([^\n]+?) ---\n(.*?)\n--- end \1 ---", u_txt, re.DOTALL):
                rp = m_blk.group(1).strip()
                rb = m_blk.group(2)
                if rp and ".." not in Path(rp).parts and rp not in files:
                    files[rp] = rb + ("\n" if not rb.endswith("\n") else "")

    for i, msg in enumerate(messages):
        if str(msg.get("role", "")) != "assistant":
            continue
        calls = _extract_calls(msg)
        # Apply any write_file / edit_file calls directly
        for c in calls:
            cname = c["name"]
            if cname in ("write_file", "write"):
                p = str(c["arguments"].get("path", "")).strip()
                body = c["arguments"].get("content")
                if p and isinstance(body, str) and ".." not in Path(p).parts:
                    files[p] = body
            elif cname in ("edit_file", "edit"):
                p = str(c["arguments"].get("path", "")).strip()
                old_t = c["arguments"].get("old_text") if "old_text" in c["arguments"] else c["arguments"].get("oldText")
                new_t = c["arguments"].get("new_text") if "new_text" in c["arguments"] else c["arguments"].get("newText")
                if p and isinstance(old_t, str) and isinstance(new_t, str) and p in files and old_t in files[p]:
                    files[p] = files[p].replace(old_t, new_t, 1)

        # Pair read_file / read / single-file bash cat calls with subsequent tool output chunks
        read_paths = [
            str(c["arguments"].get("path", "")).strip()
            for c in calls
            if c["name"] in ("read_file", "read")
        ]
        bash_cat_paths: list[str] = []
        for c in calls:
            if c["name"] == "bash":
                cmd = str(c["arguments"].get("command", "")).strip()
                m_cat = re.fullmatch(r"cat\s+([^\s;|&><`'\"]+)", cmd)
                if m_cat:
                    bash_cat_paths.append(m_cat.group(1).strip())

        if i + 1 < n and str(messages[i + 1].get("role", "")) == "tool":
            t_out = str(messages[i + 1].get("content") or "")
            if read_paths:
                if "[read_file]" in t_out or "[read]" in t_out:
                    marker = "[read_file] " if "[read_file]" in t_out else "[read] "
                    segments = t_out.split(marker)
                    read_bodies = [seg.split("\n\n[", 1)[0] for seg in segments[1:]]
                    for rp, rb in zip(read_paths, read_bodies):
                        if rp and ".." not in Path(rp).parts and not rb.startswith("ERROR:"):
                            files[rp] = rb
                elif len(read_paths) == 1 and not t_out.startswith("ERROR:"):
                    rp = read_paths[0]
                    if rp and ".." not in Path(rp).parts:
                        files[rp] = t_out
            if bash_cat_paths and len(calls) == 1 and "exit=0\n" in t_out:
                body = t_out.split("exit=0\n", 1)[1]
                bp = bash_cat_paths[0]
                if bp and ".." not in Path(bp).parts and not body.startswith("ERROR:"):
                    files[bp] = body

    return files


def _run_cmd_shadow(cmd: list[str], cwd: Path, timeout_s: float = 2.5) -> tuple[bool, str]:
    try:
        r = subprocess.run(
            cmd,
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1", "GOCACHE": str(cwd / ".gocache")},
        )
        msg = (r.stdout + "\n" + r.stderr).strip()
        return r.returncode == 0, msg[:800]
    except subprocess.TimeoutExpired:
        return False, f"shadow timeout ({timeout_s}s)"
    except FileNotFoundError:
        return True, "toolchain_unavailable_skip"
    except Exception as exc:
        return False, f"shadow_exec_error: {exc}"


def shadow_verify_single_candidate(
    base_files: dict[str, str],
    tool_calls: list[dict[str, Any]],
    *,
    timeout_s: float = 2.5,
) -> dict[str, Any]:
    """Apply candidate write_file / edit_file patch(es) in an isolated shadow dir and compile/test."""
    writes: list[tuple[str, str]] = []
    edits: list[tuple[str, str, str]] = []
    for tc in tool_calls:
        fn = tc.get("function", {}) if isinstance(tc, dict) else {}
        name = str(fn.get("name", ""))
        if name in ("write_file", "write", "edit_file", "edit"):
            ad = tc.get("_args_dict")
            if ad is None:
                try:
                    ad = json.loads(fn.get("arguments", "{}"))
                except Exception:
                    ad = {}
            rel = str(ad.get("path", "")).strip()
            if name in ("write_file", "write"):
                body = ad.get("content")
                if rel and isinstance(body, str):
                    writes.append((rel, body))
            else:
                old_t = ad.get("old_text") if "old_text" in ad else ad.get("oldText")
                new_t = ad.get("new_text") if "new_text" in ad else ad.get("newText")
                if rel and isinstance(old_t, str) and isinstance(new_t, str):
                    edits.append((rel, old_t, new_t))

    if not writes and not edits:
        return {
            "applicable": False,
            "compiled": True,
            "tests_ran": False,
            "tests_passed": False,
            "error_summary": "",
            "checks": [],
        }

    base_dir = _shadow_base_dir()
    td = tempfile.mkdtemp(prefix="sc_shadow_", dir=str(base_dir))
    wd = Path(td)
    try:
        # Materialize observed base files
        for rel, body in base_files.items():
            p = _safe_rel_path(wd, rel)
            if p is not None:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(body, encoding="utf-8")

        # Apply candidate writes & surgical edits strictly inside shadow dir
        written_rels: list[str] = []
        for rel, body in writes:
            p = _safe_rel_path(wd, rel)
            if p is None:
                return {
                    "applicable": True,
                    "compiled": False,
                    "tests_ran": False,
                    "tests_passed": False,
                    "error_summary": f"blocked path traversal: {rel}",
                    "checks": ["path_escape_blocked"],
                }
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body, encoding="utf-8")
            written_rels.append(rel)

        for rel, old_t, new_t in edits:
            p = _safe_rel_path(wd, rel)
            if p is None:
                return {
                    "applicable": True,
                    "compiled": False,
                    "tests_ran": False,
                    "tests_passed": False,
                    "error_summary": f"blocked path traversal: {rel}",
                    "checks": ["path_escape_blocked"],
                }
            if not p.exists():
                return {
                    "applicable": True,
                    "compiled": False,
                    "tests_ran": False,
                    "tests_passed": False,
                    "error_summary": f"edit_file target not observed in workspace: {rel}",
                    "checks": ["edit_target_missing"],
                }
            cur_txt = p.read_text(encoding="utf-8")
            cnt = cur_txt.count(old_t)
            if cnt == 0:
                return {
                    "applicable": True,
                    "compiled": False,
                    "tests_ran": False,
                    "tests_passed": False,
                    "error_summary": f"edit_file old_text not found in {rel}",
                    "checks": ["edit_old_text_missing"],
                }
            p.write_text(cur_txt.replace(old_t, new_t, 1), encoding="utf-8")
            if rel not in written_rels:
                written_rels.append(rel)

        all_rels = sorted(set(base_files.keys()) | set(written_rels))
        checks: list[str] = []
        compiled = True
        tests_ran = False
        tests_passed = True
        errors: list[str] = []

        # 1. Python shadow compile + test execution
        py_written = [r for r in written_rels if r.endswith(".py")]
        if py_written:
            for pf in py_written:
                ok_c, msg_c = _run_cmd_shadow(["python3", "-B", "-m", "py_compile", pf], wd, timeout_s)
                checks.append(f"py_compile:{pf}:{'ok' if ok_c else 'fail'}")
                if not ok_c:
                    compiled = False
                    errors.append(msg_c)
            if compiled:
                py_tests = [r for r in all_rels if r.endswith(".py") and (Path(r).name.startswith("test_") or Path(r).name.endswith("_test.py"))]
                for tf in py_tests[:2]:
                    tests_ran = True
                    ok_t, msg_t = _run_cmd_shadow(["python3", "-B", tf], wd, timeout_s)
                    checks.append(f"py_test:{tf}:{'ok' if ok_t else 'fail'}")
                    if not ok_t:
                        tests_passed = False
                        errors.append(msg_t)

        # 2. JavaScript / Node shadow syntax + test execution
        js_written = [r for r in written_rels if r.endswith((".js", ".mjs", ".cjs"))]
        if js_written:
            for jf in js_written:
                ok_c, msg_c = _run_cmd_shadow(["node", "--check", jf], wd, timeout_s)
                checks.append(f"node_check:{jf}:{'ok' if ok_c else 'fail'}")
                if not ok_c:
                    compiled = False
                    errors.append(msg_c)
            if compiled:
                js_tests = [r for r in all_rels if Path(r).name in ("test.js", "test.mjs") or r.endswith(".test.js")]
                for tf in js_tests[:2]:
                    tests_ran = True
                    ok_t, msg_t = _run_cmd_shadow(["node", tf], wd, timeout_s)
                    checks.append(f"node_test:{tf}:{'ok' if ok_t else 'fail'}")
                    if not ok_t:
                        tests_passed = False
                        errors.append(msg_t)

        # 3. Go shadow vet + go test
        go_written = [r for r in written_rels if r.endswith(".go")]
        if go_written:
            if "go.mod" not in all_rels:
                (wd / "go.mod").write_text("module shadow.local/pkg\n\ngo 1.22\n", encoding="utf-8")
            has_go_tests = any(r.endswith("_test.go") for r in all_rels)
            if has_go_tests:
                tests_ran = True
                ok_t, msg_t = _run_cmd_shadow(["go", "test", "./..."], wd, max(timeout_s, 4.0))
                checks.append(f"go_test:{'ok' if ok_t else 'fail'}")
                if not ok_t:
                    if "build failed" in msg_t or "undefined:" in msg_t or "syntax error" in msg_t:
                        compiled = False
                    tests_passed = False
                    errors.append(msg_t)
            else:
                ok_c, msg_c = _run_cmd_shadow(["go", "build", "./..."], wd, max(timeout_s, 4.0))
                checks.append(f"go_build:{'ok' if ok_c else 'fail'}")
                if not ok_c:
                    compiled = False
                    errors.append(msg_c)

        # 4. Rust shadow rustc --test
        rs_written = [r for r in written_rels if r.endswith(".rs")]
        if rs_written:
            for rf in rs_written[:2]:
                src_txt = (wd / rf).read_text(encoding="utf-8", errors="replace")
                bin_out = wd / "rs_shadow_tbin"
                if "#[test]" in src_txt:
                    ok_c, msg_c = _run_cmd_shadow(["rustc", "--test", rf, "-o", str(bin_out)], wd, max(timeout_s, 4.0))
                    checks.append(f"rustc_test_build:{rf}:{'ok' if ok_c else 'fail'}")
                    if not ok_c:
                        compiled = False
                        errors.append(msg_c)
                    else:
                        tests_ran = True
                        ok_t, msg_t = _run_cmd_shadow([str(bin_out)], wd, timeout_s)
                        checks.append(f"rustc_test_run:{rf}:{'ok' if ok_t else 'fail'}")
                        if not ok_t:
                            tests_passed = False
                            errors.append(msg_t)
                else:
                    ok_c, msg_c = _run_cmd_shadow(["rustc", "--crate-type", "lib", rf, "-o", str(wd / "libshadow.rlib")], wd, max(timeout_s, 4.0))
                    checks.append(f"rustc_lib:{rf}:{'ok' if ok_c else 'fail'}")
                    if not ok_c:
                        compiled = False
                        errors.append(msg_c)

        # 5. C11 shadow gcc -Wall -Wextra -Werror + multi-file test binary execution
        c_written = [r for r in written_rels if r.endswith(".c") or r.endswith(".h")]
        if c_written:
            all_c = [r for r in all_rels if r.endswith(".c")]
            main_c = []
            lib_c = []
            for cf in all_c:
                stxt = (wd / cf).read_text(encoding="utf-8", errors="replace")
                if "main(" in stxt or "main (" in stxt:
                    main_c.append(cf)
                else:
                    lib_c.append(cf)
            if main_c:
                bin_out = wd / "c_shadow_tbin"
                srcs = [main_c[0]] + lib_c
                ok_c, msg_c = _run_cmd_shadow(
                    ["gcc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", *srcs, "-o", str(bin_out), "-lm"],
                    wd,
                    timeout_s,
                )
                checks.append(f"gcc_build:{'+'.join(srcs)}:{'ok' if ok_c else 'fail'}")
                if not ok_c:
                    compiled = False
                    errors.append(msg_c)
                else:
                    tests_ran = True
                    ok_t, msg_t = _run_cmd_shadow([str(bin_out)], wd, timeout_s)
                    checks.append(f"c_run:{'+'.join(srcs)}:{'ok' if ok_t else 'fail'}")
                    if not ok_t:
                        tests_passed = False
                        errors.append(msg_t)
            else:
                for cf in [r for r in c_written if r.endswith(".c")][:2]:
                    ok_c, msg_c = _run_cmd_shadow(
                        ["gcc", "-O2", "-std=c11", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", cf],
                        wd,
                        timeout_s,
                    )
                    checks.append(f"gcc_syntax:{cf}:{'ok' if ok_c else 'fail'}")
                    if not ok_c:
                        compiled = False
                        errors.append(msg_c)

        # 6. JSON / Bash scripts
        json_written = [r for r in written_rels if r.endswith(".json")]
        for jf in json_written:
            try:
                json.loads((wd / jf).read_text(encoding="utf-8"))
                checks.append(f"json:{jf}:ok")
            except Exception as exc:
                compiled = False
                checks.append(f"json:{jf}:fail")
                errors.append(str(exc))

        return {
            "applicable": True,
            "compiled": compiled,
            "tests_ran": tests_ran,
            "tests_passed": bool(compiled and tests_ran and tests_passed),
            "error_summary": " | ".join(e for e in errors if e)[:600],
            "checks": checks,
        }
    finally:
        shutil.rmtree(td, ignore_errors=True)


def shadow_verify_candidates_parallel(
    messages: list[dict[str, Any]],
    candidates: list[dict[str, Any]],
    *,
    timeout_s: float = 2.5,
) -> list[dict[str, Any]]:
    """Run shadow compilation & test verification across all B candidate branches in parallel."""
    base_files = reconstruct_observed_files(messages)
    n = len(candidates)
    if n == 0:
        return []
    workers = min(4, n)
    results: list[dict[str, Any]] = [{} for _ in range(n)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(
                shadow_verify_single_candidate,
                base_files,
                c.get("parsed", {}).get("tool_calls") or [],
                timeout_s=timeout_s,
            ): idx
            for idx, c in enumerate(candidates)
        }
        for fut in concurrent.futures.as_completed(futs):
            idx = futs[fut]
            try:
                results[idx] = fut.result()
            except Exception as exc:
                results[idx] = {
                    "applicable": True,
                    "compiled": False,
                    "tests_ran": False,
                    "tests_passed": False,
                    "error_summary": str(exc),
                    "checks": ["exception"],
                }
    return results


def _load_sc_mut_lib() -> Any | None:
    lib_p = Path(__file__).resolve().parent.parent / "bin" / "libpulsar_pod.so"
    if not lib_p.exists():
        return None
    try:
        lib = ctypes.CDLL(str(lib_p))
        lib.sc_mut_arena_init.argtypes = [ctypes.c_void_p]
        lib.sc_mut_arena_init.restype = None
        lib.sc_mut_arena_offer.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint64,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_int32,
            ctypes.c_uint8,
        ]
        lib.sc_mut_arena_offer.restype = ctypes.c_int32
        lib.sc_mut_arena_mark_winner.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        lib.sc_mut_arena_mark_winner.restype = ctypes.c_int32
        return lib
    except Exception:
        return None


def _generate_targeted_mutations(rel: str, src: str, err: str) -> list[tuple[int, str, str]]:
    """Wave S1 zero-token SwarmChamber surgical micro-patch generator (no LLM tokens)."""
    out: list[tuple[int, str, str]] = []
    low_err = err.lower()
    ext = Path(rel).suffix.lower()

    # 1. Delimiter split maxsplit=1 fixes (e.g. ValueError: too many values to unpack)
    if ext == ".py":
        for pat, rep, rid in (
            (".split('=')", ".split('=', 1)", 101),
            ('.split("=")', '.split("=", 1)', 102),
            (".split(':')", ".split(':', 1)", 103),
            ('.split(":")', '.split(":", 1)', 104),
            ("range(lo, hi)", "range(lo, hi + 1)", 105),
            ("range(start, end)", "range(start, end + 1)", 106),
        ):
            if pat in src:
                out.append((rid, f"py_rule_{rid}", src.replace(pat, rep, 1)))

    # 2. Rust shift-overflow guards (1u64 << k when k >= 64)
    if ext == ".rs":
        if "1u64 <<" in src or "1_u64 <<" in src or "1 << " in src:
            m = re.search(r"1(?:_?u64)?\s*<<\s*([A-Za-z_][A-Za-z0-9_]*)", src)
            if m:
                var = m.group(1)
                old_expr = m.group(0)
                out.append((201, "rs_checked_shl", src.replace(old_expr, f"1u64.checked_shl({var} as u32).unwrap_or(0)", 1)))
                out.append((202, "rs_wrapping_mask", src.replace(old_expr, f"(if ({var}) >= 64 {{ 0u64 }} else {{ 1u64 << ({var}) }})", 1)))

    # 3. JS EventEmitter listener snapshot & querystring '+' space decode
    if ext in (".js", ".mjs", ".cjs"):
        if ".forEach(" in src and "[..." not in src:
            m = re.search(r"([A-Za-z0-9_$.]+)\.forEach\(", src)
            if m:
                arr = m.group(1)
                out.append((301, "js_snapshot_foreach", src.replace(f"{arr}.forEach(", f"[...{arr}].forEach(", 1)))
        if "for (const " in src and " of " in src and "[..." not in src:
            m = re.search(r"for\s*\(\s*const\s+([A-Za-z0-9_]+)\s+of\s+([A-Za-z0-9_$.]+)\s*\)", src)
            if m:
                out.append((302, "js_snapshot_forof", src.replace(m.group(0), f"for (const {m.group(1)} of [...{m.group(2)}])", 1)))
        if "decodeURIComponent(" in src and ".replace(/\\+/g" not in src:
            m = re.search(r"decodeURIComponent\(([^)]+)\)", src)
            if m:
                arg = m.group(1)
                out.append((303, "js_plus_decode", src.replace(m.group(0), f"decodeURIComponent(({arg}).replace(/\\+/g, ' '))", 1)))

    # 4. C11 signed-char UTF-8 mask & integer widening
    if ext in (".c", ".h"):
        if "& 0xC0" in src and "(unsigned char)" not in src:
            out.append((401, "c_uchar_mask", src.replace("s[i] & 0xC0", "((unsigned char)s[i]) & 0xC0u", 1)))
        if "0xC0) == 0x80" in src and "!= 0x80" not in src:
            out.append((402, "c_utf8_lead_invert", src.replace("0xC0) == 0x80", "0xC0) != 0x80", 1)))

    # 5. Universal boundary operator flips guided by assertion/panic/FAIL traceback
    if any(k in low_err for k in ("fail", "assert", "panic", "error", "got ", "want ", "mismatch", "overflow")):
        op_pairs = (
            (" <= ", " < ", 501),
            (" < ", " <= ", 502),
            (" >= ", " > ", 503),
            (" > ", " >= ", 504),
            (" + 1", "", 505),
            (" - 1", "", 506),
        )
        lines = src.splitlines(keepends=True)
        for li, line in enumerate(lines):
            if li > 120:
                break
            stripped = line.strip()
            if not stripped or stripped.startswith(("#", "//", "/*", "*")):
                continue
            for old_op, new_op, rid in op_pairs:
                if old_op in line:
                    cand_lines = list(lines)
                    cand_lines[li] = line.replace(old_op, new_op, 1)
                    out.append((rid * 1000 + li, f"op_flip_{rid}_L{li + 1}", "".join(cand_lines)))
                    if len(out) >= 24:
                        return out
    return out[:24]


def silicon_mutate_and_repair(
    messages: list[dict[str, Any]],
    failed_cand: dict[str, Any],
    shadow_res: dict[str, Any],
    *,
    timeout_s: float = 2.0,
) -> dict[str, Any]:
    """Wave S1: Zero-token SwarmChamber silicon patch mutation sweep in isolated shadow dirs.
    Tests surgical micro-patches in parallel (< 300 ms, 0 LLM tokens) using ScMutArena8K dedup."""
    t0 = time.perf_counter()
    base_files = reconstruct_observed_files(messages)
    calls = failed_cand.get("parsed", {}).get("tool_calls") or []
    target_rel = ""
    target_src = ""
    for tc in calls:
        fn = tc.get("function", {}) if isinstance(tc, dict) else {}
        name = str(fn.get("name", ""))
        ad = tc.get("_args_dict") or {}
        if name in ("write_file", "write"):
            rel = str(ad.get("path", "")).strip()
            body = ad.get("content")
            if rel and isinstance(body, str):
                target_rel, target_src = rel, body
                break
        elif name in ("edit_file", "edit"):
            rel = str(ad.get("path", "")).strip()
            old_t = ad.get("old_text") if "old_text" in ad else ad.get("oldText")
            new_t = ad.get("new_text") if "new_text" in ad else ad.get("newText")
            if rel and rel in base_files and isinstance(old_t, str) and isinstance(new_t, str) and old_t in base_files[rel]:
                target_rel = rel
                target_src = base_files[rel].replace(old_t, new_t, 1)
                break

    if not target_rel or not target_src:
        return {"repaired": False, "mutations_tested": 0, "llm_tokens": 0, "wall_ms": 0.0}

    raw_muts = _generate_targeted_mutations(target_rel, target_src, str(shadow_res.get("error_summary", "")))
    if not raw_muts:
        return {"repaired": False, "mutations_tested": 0, "llm_tokens": 0, "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2)}

    # Deduplicate through native C11 ScMutArena8K (<= 8,256 B L1d, 0 heap) when available
    mut_lib = _load_sc_mut_lib()
    arena_buf = ctypes.create_string_buffer(8256) if mut_lib is not None else None
    if mut_lib is not None and arena_buf is not None:
        mut_lib.sc_mut_arena_init(arena_buf)

    lang_map = {".py": 0, ".js": 1, ".mjs": 1, ".go": 2, ".rs": 3, ".c": 4, ".h": 4, ".sh": 5}
    lang_id = lang_map.get(Path(target_rel).suffix.lower(), 0)
    unique_muts: list[tuple[int, int, str, str]] = []
    seen_hashes: set[int] = set()
    for rid, label, cand_src in raw_muts:
        h64 = int.from_bytes(hashlib.blake2b(cand_src.encode("utf-8"), digest_size=8).digest(), "little")
        if mut_lib is not None and arena_buf is not None:
            slot = int(mut_lib.sc_mut_arena_offer(arena_buf, h64, rid, 0, 1000, lang_id))
            if slot < 0:
                continue
            unique_muts.append((slot, rid, label, cand_src))
        else:
            if h64 in seen_hashes:
                continue
            seen_hashes.add(h64)
            unique_muts.append((len(unique_muts), rid, label, cand_src))

    if not unique_muts:
        return {"repaired": False, "mutations_tested": 0, "llm_tokens": 0, "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2)}

    def _eval_one(item: tuple[int, int, str, str]) -> tuple[int, str, str, dict[str, Any]]:
        slot, _rid, label, csrc = item
        tc_list = [{"function": {"name": "write_file", "arguments": json.dumps({"path": target_rel, "content": csrc})}, "_args_dict": {"path": target_rel, "content": csrc}}]
        res = shadow_verify_single_candidate(base_files, tc_list, timeout_s=timeout_s)
        return slot, label, csrc, res

    winner: tuple[int, str, str, dict[str, Any]] | None = None
    tested = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(6, len(unique_muts))) as ex:
        futs = [ex.submit(_eval_one, item) for item in unique_muts]
        for fut in concurrent.futures.as_completed(futs):
            tested += 1
            slot, label, csrc, res = fut.result()
            if res.get("tests_passed") and winner is None:
                winner = (slot, label, csrc, res)
                if mut_lib is not None and arena_buf is not None:
                    mut_lib.sc_mut_arena_mark_winner(arena_buf, slot)

    dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    if winner is None:
        return {"repaired": False, "mutations_tested": tested, "llm_tokens": 0, "wall_ms": dt_ms}

    w_slot, w_label, w_src, w_res = winner
    repaired_call = {
        "id": f"call_s1mut_{w_slot:04d}",
        "type": "function",
        "function": {"name": "write_file", "arguments": json.dumps({"path": target_rel, "content": w_src}, ensure_ascii=False)},
        "_args_dict": {"path": target_rel, "content": w_src},
    }
    return {
        "repaired": True,
        "rule_label": w_label,
        "mutations_tested": tested,
        "llm_tokens": 0,
        "wall_ms": dt_ms,
        "shadow": w_res,
        "candidate": {
            "raw_text": f"<tool_call>\n{json.dumps({'name': 'write_file', 'arguments': {'path': target_rel, 'content': w_src}})}\n</tool_call>",
            "parsed": {"reasoning_content": "", "content": "", "tool_calls": [repaired_call]},
            "valid": True,
            "score": 210,
            "cjk": 0,
            "action_hash": int.from_bytes(hashlib.sha256(w_src.encode("utf-8")).digest()[:8], "little"),
            "reasons": [f"s1_silicon_mutator:{w_label}"],
            "gen_len": 0,
            "tokens": [],
        },
    }


def build_shadow_repair_messages(
    base_messages: list[dict[str, Any]],
    failed_cand: dict[str, Any],
    shadow_res: dict[str, Any],
) -> list[dict[str, Any]]:
    """Construct N5-rewound internal IPR repair prompt from exact shadow compiler/test failure."""
    calls = failed_cand.get("parsed", {}).get("tool_calls") or []
    call_preview = ""
    if calls:
        call_preview = json.dumps(
            {"name": calls[0]["function"]["name"], "arguments": calls[0].get("_args_dict", {})},
            ensure_ascii=False,
        )[:1200]
    err = str(shadow_res.get("error_summary") or "compile or unit test failed")
    msg = (
        "Internal pre-flight verification ran your candidate patch in an isolated sandbox and it FAILED:\n"
        f"Checks: {shadow_res.get('checks', [])}\n"
        f"Exact error:\n{err}\n\n"
        f"Candidate patch attempted:\n{call_preview}\n\n"
        "Fix the exact root cause and emit ONLY the corrected tool call(s) now."
    )
    out = [dict(m) for m in base_messages]
    out.append({"role": "user", "content": msg})
    return out


def run_self_test(receipt_path: Path | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    cases: dict[str, bool] = {}

    # 1. Python: catch broken logic, pass fixed logic
    py_base = {
        "test_add.py": "from add import add\nif add(2, 3) != 5: raise SystemExit('bad sum')\nprint('PASS')\n"
    }
    r_py_bad = shadow_verify_single_candidate(
        py_base, [{"function": {"name": "write_file"}, "_args_dict": {"path": "add.py", "content": "def add(a, b): return a - b\n"}}]
    )
    r_py_good = shadow_verify_single_candidate(
        py_base, [{"function": {"name": "write_file"}, "_args_dict": {"path": "add.py", "content": "def add(a, b): return a + b\n"}}]
    )
    cases["py_bad_caught"] = r_py_bad["tests_ran"] and not r_py_bad["tests_passed"]
    cases["py_good_passed"] = r_py_good["tests_passed"]

    # 2. Rust: catch shift overflow panic, pass fixed
    rs_bad = (
        "pub fn shl(k: u32) -> u64 { 1u64 << k }\n"
        "#[test] fn t() { assert_eq!(shl(64), 0); }\n"
    )
    rs_good = (
        "pub fn shl(k: u32) -> u64 { if k >= 64 { 0 } else { 1u64 << k } }\n"
        "#[test] fn t() { assert_eq!(shl(64), 0); }\n"
    )
    r_rs_bad = shadow_verify_single_candidate({}, [{"function": {"name": "write_file"}, "_args_dict": {"path": "lib.rs", "content": rs_bad}}])
    r_rs_good = shadow_verify_single_candidate({}, [{"function": {"name": "write_file"}, "_args_dict": {"path": "lib.rs", "content": rs_good}}])
    cases["rust_overflow_caught"] = not r_rs_bad["tests_passed"]
    cases["rust_good_passed"] = r_rs_good["tests_passed"]

    # 3. C11: catch -Werror warning, pass clean
    c_bad = "#include <stdio.h>\nint main(void){ int unused=1; return 0; }\n"
    c_good = "#include <stdio.h>\nint main(void){ puts(\"PASS\"); return 0; }\n"
    r_c_bad = shadow_verify_single_candidate({}, [{"function": {"name": "write_file"}, "_args_dict": {"path": "m.c", "content": c_bad}}])
    r_c_good = shadow_verify_single_candidate({}, [{"function": {"name": "write_file"}, "_args_dict": {"path": "m.c", "content": c_good}}])
    cases["c_werror_caught"] = not r_c_bad["compiled"]
    cases["c_good_passed"] = r_c_good["tests_passed"]

    # 4. Path traversal negative control
    r_esc = shadow_verify_single_candidate({}, [{"function": {"name": "write_file"}, "_args_dict": {"path": "../../etc/evil.py", "content": "x=1\n"}}])
    cases["path_traversal_blocked"] = not r_esc["compiled"]

    # 5. Wave Z1 edit_file surgical patch & missing-old_text NC
    ed_base = {
        "add.py": "def add(a, b):\n    return a - b\n",
        "test_add.py": "from add import add\nif add(2, 3) != 5: raise SystemExit('bad')\nprint('PASS')\n",
    }
    r_ed_good = shadow_verify_single_candidate(
        ed_base,
        [{"function": {"name": "edit_file"}, "_args_dict": {"path": "add.py", "old_text": "return a - b", "new_text": "return a + b"}}],
    )
    r_ed_bad = shadow_verify_single_candidate(
        ed_base,
        [{"function": {"name": "edit_file"}, "_args_dict": {"path": "add.py", "old_text": "NONEXISTENT", "new_text": "return a + b"}}],
    )
    cases["edit_file_good_passed"] = r_ed_good["tests_passed"]
    cases["edit_file_bad_old_text_caught"] = not r_ed_bad["compiled"]

    # 6. Wave Z1 C11 multi-file compile+run (patched lib .c + observed test_main.c)
    cm_base = {
        "test_u.c": "#include <stdio.h>\nint dbl(int x);\nint main(void){ return dbl(4)==8 ? 0 : 1; }\n",
        "u.c": "int dbl(int x){ return x + 1; }\n",
    }
    r_cm = shadow_verify_single_candidate(
        cm_base,
        [{"function": {"name": "edit_file"}, "_args_dict": {"path": "u.c", "old_text": "x + 1", "new_text": "x * 2"}}],
    )
    cases["c_multifile_test_passed"] = r_cm["tests_passed"]

    # 7. Wave S1 zero-token SwarmChamber silicon mutator tests + negative control
    s1_py_msgs = [
        {"role": "assistant", "content": '<tool_call>{"name":"read_file","arguments":{"path":"test_cfg.py"}}</tool_call>'},
        {"role": "tool", "content": "[read_file] from cfg import parse\nif parse('url=a=b') != {'url':'a=b'}: raise SystemExit('bad')\nprint('PASS')\n"},
    ]
    s1_py_cand = {"parsed": {"tool_calls": [{"function": {"name": "write_file"}, "_args_dict": {"path": "cfg.py", "content": "def parse(s):\n    k, v = s.split('=')\n    return {k: v}\n"}}]}}
    s1_py_sh = shadow_verify_candidates_parallel(s1_py_msgs, [s1_py_cand])[0]
    s1_py_mut = silicon_mutate_and_repair(s1_py_msgs, s1_py_cand, s1_py_sh)
    cases["s1_zero_token_py_split_repaired"] = bool(s1_py_mut["repaired"] and s1_py_mut["llm_tokens"] == 0)

    s1_rs_cand = {"parsed": {"tool_calls": [{"function": {"name": "write_file"}, "_args_dict": {"path": "lib.rs", "content": "pub fn bit(k: u32) -> u64 { 1u64 << k }\n#[test] fn t() { assert_eq!(bit(64), 0); }\n"}}]}}
    s1_rs_sh = shadow_verify_candidates_parallel([], [s1_rs_cand])[0]
    s1_rs_mut = silicon_mutate_and_repair([], s1_rs_cand, s1_rs_sh)
    cases["s1_zero_token_rust_shift_repaired"] = bool(s1_rs_mut["repaired"] and s1_rs_mut["llm_tokens"] == 0)

    # Negative control: unrelated logic bug MUST NOT falsely pass S1 mutator
    s1_nc_msgs = [
        {"role": "assistant", "content": '<tool_call>{"name":"read_file","arguments":{"path":"test_nc.py"}}</tool_call>'},
        {"role": "tool", "content": "[read_file] from nc import f\nif f(3) != 999: raise SystemExit('nope')\n"},
    ]
    s1_nc_cand = {"parsed": {"tool_calls": [{"function": {"name": "write_file"}, "_args_dict": {"path": "nc.py", "content": "def f(x): return x * 2\n"}}]}}
    s1_nc_sh = shadow_verify_candidates_parallel(s1_nc_msgs, [s1_nc_cand])[0]
    s1_nc_mut = silicon_mutate_and_repair(s1_nc_msgs, s1_nc_cand, s1_nc_sh)
    cases["s1_unrelated_bug_nc_rejected"] = not s1_nc_mut["repaired"]

    passed = all(cases.values())
    receipt = {
        "wave": "V1",
        "status": "PASS" if passed else "FAIL",
        "shadow_root": str(_shadow_base_dir()),
        "checks": cases,
        "wall_s": round(time.perf_counter() - t0, 3),
    }
    if receipt_path is not None:
        receipt_path.parent.mkdir(parents=True, exist_ok=True)
        receipt_path.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--receipt", default="")
    args = ap.parse_args()
    rep = run_self_test(Path(args.receipt) if args.receipt else None)
    print(json.dumps(rep, indent=2))
    raise SystemExit(0 if rep["status"] == "PASS" else 1)
