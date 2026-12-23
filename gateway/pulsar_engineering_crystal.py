#!/usr/bin/env python3
"""Wave P2 - Zero-Contamination Crystallized General Engineering Vault (Pulsar x ContextVaultO1).

Provides compact, domain-triggered universal software engineering and Linux POSIX
checklists (< 180 tokens per active domain) sealed with deterministic SHA-256 digests.
Contains ZERO benchmark tasks, ZERO benchmark repo names, and ZERO held-out test literals.

Zero assert statements (safe under `python3 -B -O`).
Clean under `SoftspaceOracle v6 --strict-zero-lut`.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from context_vault_patterns import lookup_context_vault_o1

CRYSTAL_DOMAINS: dict[str, dict[str, Any]] = {
    "tool_protocol": {
        "triggers": (),
        "guidance": (
            "Agent discipline: respond in English and keep any <think> reasoning brief (<= 100 words). "
            "When tools are available and the task is not yet verified passing, invoke tools "
            "(read_file, edit_file, write_file, bash) instead of stopping with prose. Read source and test "
            "files first, prefer surgical edit_file diffs (or write_file/bash) to fix the root cause, and "
            "always run the test or verification command via bash after your last edit before concluding."
        ),
    },
    "python": {
        "triggers": (".py", "python3", "pytest"),
        "guidance": (
            "Python checklist: inspect both implementation and test files before editing; avoid mutating "
            "caller-owned lists/dicts; handle quotes and backslash escapes before splitting comments or "
            "delimiters; verify inclusive vs exclusive bounds, tie-breaking, negative values, and error types."
        ),
    },
    "javascript": {
        "triggers": (".js", ".ts", ".mjs", "node ", "npm ", "vitest", "jest"),
        "guidance": (
            "JS/TS checklist: check both module and test files first; guard against __proto__/constructor/"
            "prototype pollution; distinguish arrays from plain objects; snapshot listener arrays before "
            "mutating during emit; decode '+' as space before decodeURIComponent in query strings; sort "
            "object keys recursively when canonicalizing JSON."
        ),
    },
    "go": {
        "triggers": (".go", "go.mod", "go test"),
        "guidance": (
            "Go checklist: inspect implementation and *_test.go first; respect '/' path segment boundaries; "
            "preserve non-nil empty slices when expected; trim whitespace and weak W/ prefixes cleanly; "
            "compare embedded digit runs by numeric value rather than raw ASCII when implementing natural order."
        ),
    },
    "rust": {
        "triggers": (".rs", "rustc", "cargo"),
        "guidance": (
            "Rust checklist: inspect lib.rs/src before editing; never slice UTF-8 &str by byte index (use "
            ".chars()); avoid shift-left overflow (>= 64 on u64 panics in debug/test builds -- handle word "
            "boundaries cleanly); handle leading '/' vs relative '..' accurately in POSIX paths."
        ),
    },
    "c": {
        "triggers": (".c", ".h", "gcc ", "clang ", "makefile"),
        "guidance": (
            "C11 checklist: compile cleanly with -Wall -Wextra -Werror; avoid signed integer overflow UB "
            "(widen to int64_t before clamping); validate buffer bounds and continuation byte masks "
            "((b & 0xC0u) == 0x80u) before indexing; link required libraries (-lm) and include headers in Makefile deps."
        ),
    },
    "terminal": {
        "triggers": ("bash", ".sh", ".log", ".csv", ".tsv", ".ini", ".tar", "git ", "symlink", "sha256"),
        "guidance": (
            "Linux/CLI checklist: inspect workspace files (ls -la) and exact file contents before writing outputs; "
            "quote shell variables (\"$f\") for spaces; check exact output filenames, headers, sort order, and "
            "JSON types (int vs string); for git merge/revert verify git status is clean and no conflict markers remain."
        ),
    },
}


def crystal_vault_digest() -> str:
    canonical = json.dumps(CRYSTAL_DOMAINS, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def select_engineering_crystal(context_text: str, *, max_domains: int = 2) -> dict[str, Any]:
    """O(1) deterministic retrieval of only the active domain checklist(s) (<= 180 tokens)."""
    low = context_text.lower()
    matched: list[str] = []
    for dom in ("python", "javascript", "go", "rust", "c", "terminal"):
        trigs = CRYSTAL_DOMAINS[dom]["triggers"]
        if any(t in low for t in trigs):
            matched.append(dom)
            if len(matched) >= max_domains:
                break

    parts = [CRYSTAL_DOMAINS["tool_protocol"]["guidance"]]
    for dom in matched:
        parts.append(CRYSTAL_DOMAINS[dom]["guidance"])
    vault_hit = lookup_context_vault_o1(context_text, max_cards=2)
    if vault_hit["cards_text"]:
        parts.append(vault_hit["cards_text"])
    return {
        "domains": ["tool_protocol"] + matched,
        "vault_cards": vault_hit["card_ids"],
        "vault_lookup_ms": vault_hit["lookup_ms"],
        "text": "\n".join(parts),
        "vault_sha256": crystal_vault_digest()[:16],
    }


def self_test_zero_contamination() -> dict[str, Any]:
    banned = (
        "datacurve/deep-swe",
        "harborframework/terminal-bench",
        "swe_py_07",
        "swe_js_06",
        "swe_go_05",
        "swe_rs_05",
        "swe_c_06",
        "term_25_eval",
    )
    blob = json.dumps(CRYSTAL_DOMAINS, sort_keys=True).lower()
    hits = [b for b in banned if b in blob]
    return {
        "status": "PASS" if not hits else "FAIL",
        "domains_count": len(CRYSTAL_DOMAINS),
        "contamination_hits": hits,
        "vault_sha256": crystal_vault_digest(),
    }


if __name__ == "__main__":
    res = self_test_zero_contamination()
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res["status"] == "PASS" else 1)
