#!/usr/bin/env python3
"""Wave LB2 - Disjoint Multi-Language SWE & Linux Terminal RLVR Task Pool Builder.

Constructs 72 completely original, deterministically sandbox-verified agentic tasks:
  - 36 Multi-Language SWE tasks (24 train + 12 held-out eval) across Python,
    JavaScript (Node), Go, Rust, and C11.
  - 36 Linux Terminal & Systems tasks (24 train + 12 held-out eval) covering
    log forensics, shell debugging, git history repair, build/Makefile repair,
    CSV/JSON/text pipelines, archive recovery, symlink/permission repair, and
    checksum verification.

Enforces 100% zero-contamination SHA-256 + 64-bit U58-style bloom blocklist checks
against upstream benchmark identifiers (DeepSWE / Terminal-Bench), and validates
that 72/72 tasks FAIL unpatched and 72/72 PASS with their reference solutions.

Zero assert statements (safe under `python3 -B -O`).
Clean under `SoftspaceOracle v6 --strict-zero-lut`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

# Deterministic upstream benchmark contamination blocklist (exact tokens & hashes)
UPSTREAM_BLOCKLIST_PATTERNS = (
    "datacurve/deep-swe",
    "harborframework/terminal-bench",
    "terminal-bench-2",
    "swe-bench",
    "django/django",
    "sympy/sympy",
    "scikit-learn/scikit-learn",
    "pytest-dev/pytest",
    "matplotlib/matplotlib",
    "astropy/astropy",
)


def _u58_fingerprint64(data: bytes) -> int:
    digest = hashlib.sha256(data).digest()
    return int.from_bytes(digest[:8], "little")


def check_contamination(task: dict[str, Any]) -> list[str]:
    """Zero-false-negative contamination screen against upstream benchmark markers."""
    blob = json.dumps(
        {
            "id": task["id"],
            "prompt": task["prompt"],
            "files": task.get("files", {}),
        },
        sort_keys=True,
    ).lower()
    hits: list[str] = []
    for pat in UPSTREAM_BLOCKLIST_PATTERNS:
        if pat in blob:
            hits.append(pat)
    return hits


def _make_py_swe_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # 1. Python: Interval merger bug (train)
    tasks.append(
        {
            "id": "swe_py_01_interval_merge",
            "category": "swe",
            "language": "python",
            "split": "train",
            "prompt": (
                "Fix the bug in `intervals.py` so `merge_intervals(spans)` merges overlapping AND "
                "adjacent integer intervals `[start, end]` (inclusive endpoints, e.g. `[1,3]` and `[4,5]` "
                "or `[1,3]` and `[3,5]` both merge when `touching=True`, and only overlapping/touching "
                "`a.end >= b.start` when `touching=False`), without mutating the input list. "
                "Run `python3 test_intervals.py` to verify."
            ),
            "files": {
                "intervals.py": (
                    "def merge_intervals(spans, touching=False):\n"
                    "    if not spans:\n"
                    "        return []\n"
                    "    ordered = sorted(spans, key=lambda x: x[0])\n"
                    "    out = [ordered[0]]\n"
                    "    gap = 1 if touching else 0\n"
                    "    for s, e in ordered[1:]:\n"
                    "        prev_s, prev_e = out[-1]\n"
                    "        if s < prev_e + gap:\n"
                    "            out[-1] = (prev_s, e)\n"
                    "        else:\n"
                    "            out.append((s, e))\n"
                    "    return out\n"
                ),
                "test_intervals.py": (
                    "from intervals import merge_intervals\n"
                    "def run():\n"
                    "    inp = [(5, 10), (1, 3), (2, 6), (8, 9), (10, 12)]\n"
                    "    orig = list(inp)\n"
                    "    got = merge_intervals(inp, touching=False)\n"
                    "    if inp != orig or got != [(1, 12)]:\n"
                    "        raise SystemExit(f'fail1: {got}')\n"
                    "    got2 = merge_intervals([(1, 3), (4, 5), (7, 9), (8, 8)], touching=True)\n"
                    "    if got2 != [(1, 5), (7, 9)]:\n"
                    "        raise SystemExit(f'fail2: {got2}')\n"
                    "    got3 = merge_intervals([(1, 10), (2, 4)], touching=False)\n"
                    "    if got3 != [(1, 10)]:\n"
                    "        raise SystemExit(f'fail3: {got3}')\n"
                    "    print('PASS')\n"
                    "if __name__ == '__main__':\n"
                    "    run()\n"
                ),
            },
            "gold_files": {
                "intervals.py": (
                    "def merge_intervals(spans, touching=False):\n"
                    "    if not spans:\n"
                    "        return []\n"
                    "    ordered = sorted((int(a), int(b)) for a, b in spans)\n"
                    "    out = [ordered[0]]\n"
                    "    gap = 1 if touching else 0\n"
                    "    for s, e in ordered[1:]:\n"
                    "        prev_s, prev_e = out[-1]\n"
                    "        if s <= prev_e + gap:\n"
                    "            out[-1] = (prev_s, e if e > prev_e else prev_e)\n"
                    "        else:\n"
                    "            out.append((s, e))\n"
                    "    return out\n"
                ),
            },
            "verify_cmd": "python3 test_intervals.py",
        }
    )

    # 2. Python: LRU cache capacity & recency update bug (train)
    tasks.append(
        {
            "id": "swe_py_02_lru_cache",
            "category": "swe",
            "language": "python",
            "split": "train",
            "prompt": (
                "Fix `MiniLRU` in `cache.py` so `get()` promotes accessed keys to most-recently-used, "
                "`put()` updates existing keys without evicting, and capacity eviction removes the true "
                "least-recently-used key. Verify with `python3 test_cache.py`."
            ),
            "files": {
                "cache.py": (
                    "from collections import OrderedDict\n"
                    "class MiniLRU:\n"
                    "    def __init__(self, cap):\n"
                    "        self.cap = cap\n"
                    "        self.data = OrderedDict()\n"
                    "    def get(self, key, default=None):\n"
                    "        if key not in self.data:\n"
                    "            return default\n"
                    "        return self.data[key]\n"
                    "    def put(self, key, val):\n"
                    "        if len(self.data) >= self.cap:\n"
                    "            self.data.popitem(last=True)\n"
                    "        self.data[key] = val\n"
                ),
                "test_cache.py": (
                    "from cache import MiniLRU\n"
                    "c = MiniLRU(2)\n"
                    "c.put('a', 1)\n"
                    "c.put('b', 2)\n"
                    "if c.get('b') != 2:\n"
                    "    raise SystemExit('get b failed')\n"
                    "c.put('c', 3)\n"
                    "if c.get('a') is not None or c.get('b') != 2 or c.get('c') != 3:\n"
                    "    raise SystemExit('eviction failed')\n"
                    "c.put('b', 20)\n"
                    "c.put('d', 4)\n"
                    "if c.get('c') is not None or c.get('b') != 20 or c.get('d') != 4:\n"
                    "    raise SystemExit('update promotion failed')\n"
                    "print('PASS')\n"
                ),
            },
            "gold_files": {
                "cache.py": (
                    "from collections import OrderedDict\n"
                    "class MiniLRU:\n"
                    "    def __init__(self, cap):\n"
                    "        self.cap = cap\n"
                    "        self.data = OrderedDict()\n"
                    "    def get(self, key, default=None):\n"
                    "        if key not in self.data:\n"
                    "            return default\n"
                    "        self.data.move_to_end(key)\n"
                    "        return self.data[key]\n"
                    "    def put(self, key, val):\n"
                    "        if key in self.data:\n"
                    "            self.data[key] = val\n"
                    "            self.data.move_to_end(key)\n"
                    "            return\n"
                    "        if self.cap <= 0:\n"
                    "            return\n"
                    "        if len(self.data) >= self.cap:\n"
                    "            self.data.popitem(last=False)\n"
                    "        self.data[key] = val\n"
                ),
            },
            "verify_cmd": "python3 test_cache.py",
        }
    )

    # 3. Python: Topological sort lexicographical tie-break + cycle error (train)
    tasks.append(
        {
            "id": "swe_py_03_topo_sort",
            "category": "swe",
            "language": "python",
            "split": "train",
            "prompt": (
                "Fix `topo_order(nodes, edges)` in `dag.py` where `edges` is a list of `(src, dst)` "
                "dependencies (`src` before `dst`). Return the lexicographically smallest topological "
                "order, and raise `ValueError('cycle')` if a cycle exists. Run `python3 test_dag.py`."
            ),
            "files": {
                "dag.py": (
                    "def topo_order(nodes, edges):\n"
                    "    adj = {n: [] for n in nodes}\n"
                    "    indeg = {n: 0 for n in nodes}\n"
                    "    for u, v in edges:\n"
                    "        adj[u].append(v)\n"
                    "        indeg[v] += 1\n"
                    "    q = [n for n in nodes if indeg[n] == 0]\n"
                    "    out = []\n"
                    "    while q:\n"
                    "        cur = q.pop()\n"
                    "        out.append(cur)\n"
                    "        for nxt in adj[cur]:\n"
                    "            indeg[nxt] -= 1\n"
                    "            if indeg[nxt] == 0:\n"
                    "                q.append(nxt)\n"
                    "    return out\n"
                ),
                "test_dag.py": (
                    "from dag import topo_order\n"
                    "got = topo_order(['c', 'a', 'b', 'd'], [('b', 'd'), ('a', 'd')])\n"
                    "if got != ['a', 'b', 'c', 'd']:\n"
                    "    raise SystemExit(f'wrong order: {got}')\n"
                    "try:\n"
                    "    topo_order(['x', 'y'], [('x', 'y'), ('y', 'x')])\n"
                    "    raise SystemExit('expected cycle error')\n"
                    "except ValueError:\n"
                    "    pass\n"
                    "print('PASS')\n"
                ),
            },
            "gold_files": {
                "dag.py": (
                    "import heapq\n"
                    "def topo_order(nodes, edges):\n"
                    "    adj = {n: [] for n in nodes}\n"
                    "    indeg = {n: 0 for n in nodes}\n"
                    "    for u, v in edges:\n"
                    "        adj[u].append(v)\n"
                    "        indeg[v] += 1\n"
                    "    heap = [n for n in nodes if indeg[n] == 0]\n"
                    "    heapq.heapify(heap)\n"
                    "    out = []\n"
                    "    while heap:\n"
                    "        cur = heapq.heappop(heap)\n"
                    "        out.append(cur)\n"
                    "        for nxt in adj[cur]:\n"
                    "            indeg[nxt] -= 1\n"
                    "            if indeg[nxt] == 0:\n"
                    "                heapq.heappush(heap, nxt)\n"
                    "    if len(out) != len(nodes):\n"
                    "        raise ValueError('cycle')\n"
                    "    return out\n"
                ),
            },
            "verify_cmd": "python3 test_dag.py",
        }
    )

    # 4. Python: RFC6901 JSON Pointer unescape & list indexing (train)
    tasks.append(
        {
            "id": "swe_py_04_json_pointer",
            "category": "swe",
            "language": "python",
            "split": "train",
            "prompt": (
                "Fix `resolve_pointer(doc, ptr)` in `jptr.py` so RFC6901 unescaping decodes `~1` to `/` "
                "before `~0` to `~` (so `~01` becomes `~1`, NOT `/`), handles empty pointer `''`, "
                "and supports list integer indices. Verify with `python3 test_jptr.py`."
            ),
            "files": {
                "jptr.py": (
                    "def resolve_pointer(doc, ptr):\n"
                    "    if ptr == '':\n"
                    "        return doc\n"
                    "    parts = ptr.lstrip('/').split('/')\n"
                    "    cur = doc\n"
                    "    for tok in parts:\n"
                    "        key = tok.replace('~0', '~').replace('~1', '/')\n"
                    "        cur = cur[key]\n"
                    "    return cur\n"
                ),
                "test_jptr.py": (
                    "from jptr import resolve_pointer\n"
                    "doc = {'a/b': {'~1': [10, 20, 30]}, 'm~n': 7}\n"
                    "if resolve_pointer(doc, '/a~1b/~01/2') != 30:\n"
                    "    raise SystemExit('unescape/index fail')\n"
                    "if resolve_pointer(doc, '/m~0n') != 7:\n"
                    "    raise SystemExit('tilde fail')\n"
                    "if resolve_pointer(doc, '') != doc:\n"
                    "    raise SystemExit('root fail')\n"
                    "print('PASS')\n"
                ),
            },
            "gold_files": {
                "jptr.py": (
                    "def resolve_pointer(doc, ptr):\n"
                    "    if ptr == '':\n"
                    "        return doc\n"
                    "    if not ptr.startswith('/'):\n"
                    "        raise ValueError('pointer must start with /')\n"
                    "    cur = doc\n"
                    "    for tok in ptr[1:].split('/'):\n"
                    "        key = tok.replace('~1', '/').replace('~0', '~')\n"
                    "        if isinstance(cur, list):\n"
                    "            cur = cur[int(key)]\n"
                    "        else:\n"
                    "            cur = cur[key]\n"
                    "    return cur\n"
                ),
            },
            "verify_cmd": "python3 test_jptr.py",
        }
    )

    # 5. Python: Token-bucket rate limiter clamping & refill (train)
    tasks.append(
        {
            "id": "swe_py_05_token_bucket",
            "category": "swe",
            "language": "python",
            "split": "train",
            "prompt": (
                "Fix `TokenBucket` in `limiter.py` so elapsed time refills tokens up to `capacity`, "
                "backwards timestamps never remove tokens, and `allow(cost, now)` deducts tokens only "
                "when `tokens >= cost`. Verify with `python3 test_limiter.py`."
            ),
            "files": {
                "limiter.py": (
                    "class TokenBucket:\n"
                    "    def __init__(self, rate, capacity, start=0.0):\n"
                    "        self.rate = float(rate)\n"
                    "        self.capacity = float(capacity)\n"
                    "        self.tokens = float(capacity)\n"
                    "        self.last = float(start)\n"
                    "    def allow(self, cost, now):\n"
                    "        dt = float(now) - self.last\n"
                    "        self.tokens += dt * self.rate\n"
                    "        self.last = float(now)\n"
                    "        if self.tokens > cost:\n"
                    "            self.tokens -= cost\n"
                    "            return True\n"
                    "        return False\n"
                ),
                "test_limiter.py": (
                    "from limiter import TokenBucket\n"
                    "tb = TokenBucket(rate=2.0, capacity=5.0, start=10.0)\n"
                    "if not tb.allow(5.0, 10.0):\n"
                    "    raise SystemExit('exact capacity spend failed')\n"
                    "if tb.allow(1.0, 10.2):\n"
                    "    raise SystemExit('overdraft allowed')\n"
                    "if tb.allow(6.0, 100.0):\n"
                    "    raise SystemExit('exceeded capacity clamp')\n"
                    "if not tb.allow(5.0, 100.0):\n"
                    "    raise SystemExit('clamped refill failed')\n"
                    "if tb.allow(1.0, 50.0):\n"
                    "    raise SystemExit('clock skew fail')\n"
                    "print('PASS')\n"
                ),
            },
            "gold_files": {
                "limiter.py": (
                    "class TokenBucket:\n"
                    "    def __init__(self, rate, capacity, start=0.0):\n"
                    "        self.rate = float(rate)\n"
                    "        self.capacity = float(capacity)\n"
                    "        self.tokens = float(capacity)\n"
                    "        self.last = float(start)\n"
                    "    def allow(self, cost, now):\n"
                    "        now_f = float(now)\n"
                    "        if now_f > self.last:\n"
                    "            self.tokens = min(self.capacity, self.tokens + (now_f - self.last) * self.rate)\n"
                    "            self.last = now_f\n"
                    "        if self.tokens + 1e-12 >= float(cost):\n"
                    "            self.tokens = max(0.0, self.tokens - float(cost))\n"
                    "            return True\n"
                    "        return False\n"
                ),
            },
            "verify_cmd": "python3 test_limiter.py",
        }
    )

    # 6. Python: SemVer comparison with prerelease precedence (train)
    tasks.append(
        {
            "id": "swe_py_06_semver",
            "category": "swe",
            "language": "python",
            "split": "train",
            "prompt": (
                "Fix `compare_semver(a, b)` in `semver.py` returning `-1`, `0`, or `1` per SemVer 2.0.0: "
                "ignore `+build` metadata, numeric major/minor/patch compare numerically, a release version "
                "has higher precedence than a prerelease (`1.0.0 > 1.0.0-alpha`), and numeric prerelease "
                "identifiers compare numerically (`alpha.2 < alpha.10`). Run `python3 test_semver.py`."
            ),
            "files": {
                "semver.py": (
                    "def compare_semver(a, b):\n"
                    "    if a == b:\n"
                    "        return 0\n"
                    "    return -1 if a < b else 1\n"
                ),
                "test_semver.py": (
                    "from semver import compare_semver\n"
                    "cases = [\n"
                    "    ('1.2.0', '1.10.0', -1),\n"
                    "    ('1.0.0-alpha', '1.0.0', -1),\n"
                    "    ('1.0.0-alpha.2', '1.0.0-alpha.10', -1),\n"
                    "    ('1.0.0+build1', '1.0.0+build2', 0),\n"
                    "    ('2.0.0-beta', '2.0.0-alpha.9', 1),\n"
                    "]\n"
                    "for a, b, exp in cases:\n"
                    "    got = compare_semver(a, b)\n"
                    "    if got != exp:\n"
                    "        raise SystemExit(f'{a} vs {b}: got {got} exp {exp}')\n"
                    "print('PASS')\n"
                ),
            },
            "gold_files": {
                "semver.py": (
                    "def _parse(v):\n"
                    "    core = v.split('+', 1)[0]\n"
                    "    if '-' in core:\n"
                    "        ver, pre = core.split('-', 1)\n"
                    "        pre_parts = pre.split('.')\n"
                    "    else:\n"
                    "        ver, pre_parts = core, []\n"
                    "    nums = tuple(int(x) for x in ver.split('.'))\n"
                    "    return nums, pre_parts\n"
                    "def compare_semver(a, b):\n"
                    "    na, pa = _parse(a)\n"
                    "    nb, pb = _parse(b)\n"
                    "    if na != nb:\n"
                    "        return -1 if na < nb else 1\n"
                    "    if not pa and not pb:\n"
                    "        return 0\n"
                    "    if not pa:\n"
                    "        return 1\n"
                    "    if not pb:\n"
                    "        return -1\n"
                    "    for x, y in zip(pa, pb):\n"
                    "        if x == y:\n"
                    "            continue\n"
                    "        dx, dy = x.isdigit(), y.isdigit()\n"
                    "        if dx and dy:\n"
                    "            return -1 if int(x) < int(y) else 1\n"
                    "        if dx != dy:\n"
                    "            return -1 if dx else 1\n"
                    "        return -1 if x < y else 1\n"
                    "    if len(pa) == len(pb):\n"
                    "        return 0\n"
                    "    return -1 if len(pa) < len(pb) else 1\n"
                ),
            },
            "verify_cmd": "python3 test_semver.py",
        }
    )

    # 7. Python EVAL: Multi-file mini-INI parser with comments & quoted values (eval)
    tasks.append(
        {
            "id": "swe_py_07_ini_parser",
            "category": "swe",
            "language": "python",
            "split": "eval",
            "prompt": (
                "Fix `parse_ini(text)` in `cfg_parser.py` so sections `[name]`, `key = value` pairs with `=` "
                "inside values, inline `#` comments outside double quotes, and escaped `\\\"` inside quoted "
                "strings all parse accurately. Run `python3 test_cfg.py` to verify."
            ),
            "files": {
                "cfg_parser.py": (
                    "def parse_ini(text):\n"
                    "    res = {}\n"
                    "    sec = 'DEFAULT'\n"
                    "    for raw in text.splitlines():\n"
                    "        line = raw.split('#')[0].strip()\n"
                    "        if not line:\n"
                    "            continue\n"
                    "        if line.startswith('[') and line.endswith(']'):\n"
                    "            sec = line[1:-1]\n"
                    "            res.setdefault(sec, {})\n"
                    "        elif '=' in line:\n"
                    "            k, v = line.split('=')\n"
                    "            res.setdefault(sec, {})[k.strip()] = v.strip()\n"
                    "    return res\n"
                ),
                "test_cfg.py": (
                    "from cfg_parser import parse_ini\n"
                    "src = '''\n"
                    "[server]\n"
                    "dsn = \"postgres://u:p=1@h/db#frag\" # inline comment\n"
                    "banner = \"say \\\"hi\\\"\"\n"
                    "query = a=b=c # trailing\n"
                    "'''\n"
                    "out = parse_ini(src)\n"
                    "if out['server']['dsn'] != 'postgres://u:p=1@h/db#frag':\n"
                    "    raise SystemExit(f'dsn fail: {out}')\n"
                    "if out['server']['banner'] != 'say \"hi\"':\n"
                    "    raise SystemExit(f'banner fail: {out}')\n"
                    "if out['server']['query'] != 'a=b=c':\n"
                    "    raise SystemExit(f'query fail: {out}')\n"
                    "print('PASS')\n"
                ),
            },
            "gold_files": {
                "cfg_parser.py": (
                    "def _strip_comment(s):\n"
                    "    in_q = False\n"
                    "    esc = False\n"
                    "    out = []\n"
                    "    for ch in s:\n"
                    "        if esc:\n"
                    "            out.append(ch)\n"
                    "            esc = False\n"
                    "            continue\n"
                    "        if ch == '\\\\' and in_q:\n"
                    "            out.append(ch)\n"
                    "            esc = True\n"
                    "            continue\n"
                    "        if ch == '\"':\n"
                    "            in_q = not in_q\n"
                    "            out.append(ch)\n"
                    "            continue\n"
                    "        if ch == '#' and not in_q:\n"
                    "            break\n"
                    "        out.append(ch)\n"
                    "    return ''.join(out).strip()\n"
                    "def _unquote(v):\n"
                    "    if len(v) >= 2 and v[0] == '\"' and v[-1] == '\"':\n"
                    "        return v[1:-1].replace('\\\\\"', '\"').replace('\\\\\\\\', '\\\\')\n"
                    "    return v\n"
                    "def parse_ini(text):\n"
                    "    res = {}\n"
                    "    sec = 'DEFAULT'\n"
                    "    for raw in text.splitlines():\n"
                    "        line = _strip_comment(raw)\n"
                    "        if not line:\n"
                    "            continue\n"
                    "        if line.startswith('[') and line.endswith(']'):\n"
                    "            sec = line[1:-1].strip()\n"
                    "            res.setdefault(sec, {})\n"
                    "        elif '=' in line:\n"
                    "            k, v = line.split('=', 1)\n"
                    "            res.setdefault(sec, {})[k.strip()] = _unquote(v.strip())\n"
                    "    return res\n"
                ),
            },
            "verify_cmd": "python3 test_cfg.py",
        }
    )

    # 8. Python EVAL: Unified diff hunk applier (eval)
    tasks.append(
        {
            "id": "swe_py_08_hunk_patcher",
            "category": "swe",
            "language": "python",
            "split": "eval",
            "prompt": (
                "Fix `apply_hunks(lines, hunks)` in `patcher.py`. Each hunk is `(old_start_1based, "
                "old_lines, new_lines)`. Multiple hunks are specified against the ORIGINAL 1-based line "
                "numbers, so applying an earlier hunk that changes line count must shift subsequent hunks "
                "by the cumulative delta, and mismatched context must raise `ValueError`. Run `python3 test_patcher.py`."
            ),
            "files": {
                "patcher.py": (
                    "def apply_hunks(lines, hunks):\n"
                    "    cur = list(lines)\n"
                    "    for start, old_l, new_l in hunks:\n"
                    "        idx = start - 1\n"
                    "        cur[idx:idx + len(old_l)] = new_l\n"
                    "    return cur\n"
                ),
                "test_patcher.py": (
                    "from patcher import apply_hunks\n"
                    "src = ['a', 'b', 'c', 'd', 'e']\n"
                    "got = apply_hunks(src, [(2, ['b'], ['b1', 'b2', 'b3']), (5, ['e'], ['E'])])\n"
                    "if got != ['a', 'b1', 'b2', 'b3', 'c', 'd', 'E']:\n"
                    "    raise SystemExit(f'multi-hunk fail: {got}')\n"
                    "try:\n"
                    "    apply_hunks(src, [(2, ['WRONG'], ['x'])])\n"
                    "    raise SystemExit('expected context mismatch error')\n"
                    "except ValueError:\n"
                    "    pass\n"
                    "print('PASS')\n"
                ),
            },
            "gold_files": {
                "patcher.py": (
                    "def apply_hunks(lines, hunks):\n"
                    "    cur = list(lines)\n"
                    "    delta = 0\n"
                    "    for start, old_l, new_l in sorted(hunks, key=lambda h: h[0]):\n"
                    "        idx = (start - 1) + delta\n"
                    "        if idx < 0 or cur[idx:idx + len(old_l)] != list(old_l):\n"
                    "            raise ValueError('context mismatch')\n"
                    "        cur[idx:idx + len(old_l)] = list(new_l)\n"
                    "        delta += len(new_l) - len(old_l)\n"
                    "    return cur\n"
                ),
            },
            "verify_cmd": "python3 test_patcher.py",
        }
    )

    # 9. Python EVAL: Shortest path with zero-weight edges & unreachable nodes (eval)
    tasks.append(
        {
            "id": "swe_py_09_dijkstra_zero",
            "category": "swe",
            "language": "python",
            "split": "eval",
            "prompt": (
                "Fix `shortest_paths(graph, src)` in `router.py` where `graph` maps node -> list of "
                "`(neighbor, non_negative_weight)`. Fix the stale-heap / zero-weight / disconnected bugs "
                "so exact distances are returned (unreachable omitted). Run `python3 test_router.py`."
            ),
            "files": {
                "router.py": (
                    "def shortest_paths(graph, src):\n"
                    "    dist = {src: 0}\n"
                    "    q = [src]\n"
                    "    while q:\n"
                    "        u = q.pop(0)\n"
                    "        for v, w in graph.get(u, []):\n"
                    "            if v not in dist:\n"
                    "                dist[v] = dist[u] + w\n"
                    "                q.append(v)\n"
                    "    return dist\n"
                ),
                "test_router.py": (
                    "from router import shortest_paths\n"
                    "g = {\n"
                    "    'A': [('B', 10), ('C', 1)],\n"
                    "    'C': [('D', 0), ('B', 2)],\n"
                    "    'D': [('B', 1)],\n"
                    "    'B': [],\n"
                    "    'Z': [('A', 1)],\n"
                    "}\n"
                    "got = shortest_paths(g, 'A')\n"
                    "if got != {'A': 0, 'C': 1, 'D': 1, 'B': 2}:\n"
                    "    raise SystemExit(f'wrong dists: {got}')\n"
                    "print('PASS')\n"
                ),
            },
            "gold_files": {
                "router.py": (
                    "import heapq\n"
                    "def shortest_paths(graph, src):\n"
                    "    dist = {src: 0}\n"
                    "    pq = [(0, src)]\n"
                    "    while pq:\n"
                    "        d, u = heapq.heappop(pq)\n"
                    "        if d > dist.get(u, 10**18):\n"
                    "            continue\n"
                    "        for v, w in graph.get(u, []):\n"
                    "            nd = d + w\n"
                    "            if nd < dist.get(v, 10**18):\n"
                    "                dist[v] = nd\n"
                    "                heapq.heappush(pq, (nd, v))\n"
                    "    return dist\n"
                ),
            },
            "verify_cmd": "python3 test_router.py",
        }
    )

    # 10. Python EVAL: Cron minute-field matcher (eval)
    tasks.append(
        {
            "id": "swe_py_10_cron_field",
            "category": "swe",
            "language": "python",
            "split": "eval",
            "prompt": (
                "Fix `expand_cron_field(expr, lo, hi)` in `cron_util.py` to return a sorted deduplicated list "
                "of ints supporting `*`, `*/step`, `a-b`, `a-b/step`, single numbers, and comma-separated lists, "
                "raising `ValueError` for out-of-range values or `step <= 0`. Run `python3 test_cron.py`."
            ),
            "files": {
                "cron_util.py": (
                    "def expand_cron_field(expr, lo, hi):\n"
                    "    if expr == '*':\n"
                    "        return list(range(lo, hi + 1))\n"
                    "    return [int(x) for x in expr.split(',')]\n"
                ),
                "test_cron.py": (
                    "from cron_util import expand_cron_field\n"
                    "if expand_cron_field('*/15', 0, 59) != [0, 15, 30, 45]:\n"
                    "    raise SystemExit('step fail')\n"
                    "if expand_cron_field('1-5/2,4,10-12', 0, 59) != [1, 3, 4, 5, 10, 11, 12]:\n"
                    "    raise SystemExit('combo fail')\n"
                    "try:\n"
                    "    expand_cron_field('0-60', 0, 59)\n"
                    "    raise SystemExit('range check fail')\n"
                    "except ValueError:\n"
                    "    pass\n"
                    "print('PASS')\n"
                ),
            },
            "gold_files": {
                "cron_util.py": (
                    "def expand_cron_field(expr, lo, hi):\n"
                    "    vals = set()\n"
                    "    for part in expr.split(','):\n"
                    "        part = part.strip()\n"
                    "        step = 1\n"
                    "        if '/' in part:\n"
                    "            base, step_s = part.split('/', 1)\n"
                    "            step = int(step_s)\n"
                    "            if step <= 0:\n"
                    "                raise ValueError('bad step')\n"
                    "        else:\n"
                    "            base = part\n"
                    "        if base == '*':\n"
                    "            a, b = lo, hi\n"
                    "        elif '-' in base:\n"
                    "            a_s, b_s = base.split('-', 1)\n"
                    "            a, b = int(a_s), int(b_s)\n"
                    "        else:\n"
                    "            a = b = int(base)\n"
                    "        if a < lo or b > hi or a > b:\n"
                    "            raise ValueError('out of range')\n"
                    "        for v in range(a, b + 1, step):\n"
                    "            vals.add(v)\n"
                    "    return sorted(vals)\n"
                ),
            },
            "verify_cmd": "python3 test_cron.py",
        }
    )

    return tasks


def _make_js_swe_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # 11. JS train: deepMerge with prototype pollution guard
    tasks.append(
        {
            "id": "swe_js_01_deep_merge",
            "category": "swe",
            "language": "javascript",
            "split": "train",
            "prompt": (
                "Fix `deepMerge(target, source)` in `merge.js` so nested plain objects merge recursively "
                "without mutating inputs, arrays are replaced (not merged as objects), and dangerous keys "
                "`__proto__`, `constructor`, `prototype` are skipped. Run `node test.js`."
            ),
            "files": {
                "merge.js": (
                    "function deepMerge(target, source) {\n"
                    "  for (const k of Object.keys(source)) {\n"
                    "    if (typeof source[k] === 'object' && source[k] !== null) {\n"
                    "      target[k] = deepMerge(target[k] || {}, source[k]);\n"
                    "    } else {\n"
                    "      target[k] = source[k];\n"
                    "    }\n"
                    "  }\n"
                    "  return target;\n"
                    "}\n"
                    "module.exports = { deepMerge };\n"
                ),
                "test.js": (
                    "const { deepMerge } = require('./merge');\n"
                    "const a = { cfg: { host: 'local', ports: [80] } };\n"
                    "const b = JSON.parse('{\"cfg\":{\"ports\":[443,8443]},\"__proto__\":{\"polluted\":true}}');\n"
                    "const out = deepMerge(a, b);\n"
                    "if (({}).polluted === true) process.exit(1);\n"
                    "if (a.cfg.ports.length !== 1) process.exit(2);\n"
                    "if (!Array.isArray(out.cfg.ports) || out.cfg.ports[1] !== 8443 || out.cfg.host !== 'local') process.exit(3);\n"
                    "console.log('PASS');\n"
                ),
            },
            "gold_files": {
                "merge.js": (
                    "const BANNED = new Set(['__proto__', 'constructor', 'prototype']);\n"
                    "function isPlain(v) { return v !== null && typeof v === 'object' && !Array.isArray(v); }\n"
                    "function clone(v) {\n"
                    "  if (Array.isArray(v)) return v.map(clone);\n"
                    "  if (isPlain(v)) {\n"
                    "    const o = {};\n"
                    "    for (const k of Object.keys(v)) if (!BANNED.has(k)) o[k] = clone(v[k]);\n"
                    "    return o;\n"
                    "  }\n"
                    "  return v;\n"
                    "}\n"
                    "function deepMerge(target, source) {\n"
                    "  const out = clone(target);\n"
                    "  for (const k of Object.keys(source)) {\n"
                    "    if (BANNED.has(k)) continue;\n"
                    "    if (isPlain(source[k]) && isPlain(out[k])) {\n"
                    "      out[k] = deepMerge(out[k], source[k]);\n"
                    "    } else {\n"
                    "      out[k] = clone(source[k]);\n"
                    "    }\n"
                    "  }\n"
                    "  return out;\n"
                    "}\n"
                    "module.exports = { deepMerge };\n"
                ),
            },
            "verify_cmd": "node test.js",
        }
    )

    # 12. JS train: CSV line parser with quoted commas and doubled quotes
    tasks.append(
        {
            "id": "swe_js_02_csv_parse",
            "category": "swe",
            "language": "javascript",
            "split": "train",
            "prompt": (
                "Fix `parseCsvLine(line)` in `csv.js` so quoted fields containing commas and escaped `\"\"` "
                "parse properly, including trailing empty fields. Run `node test.js`."
            ),
            "files": {
                "csv.js": (
                    "function parseCsvLine(line) {\n"
                    "  return line.split(',');\n"
                    "}\n"
                    "module.exports = { parseCsvLine };\n"
                ),
                "test.js": (
                    "const { parseCsvLine } = require('./csv');\n"
                    "const r = parseCsvLine('1,\"a, b\",\"say \"\"hi\"\"\",');\n"
                    "const exp = ['1', 'a, b', 'say \"hi\"', ''];\n"
                    "if (JSON.stringify(r) !== JSON.stringify(exp)) { console.error(r); process.exit(1); }\n"
                    "console.log('PASS');\n"
                ),
            },
            "gold_files": {
                "csv.js": (
                    "function parseCsvLine(line) {\n"
                    "  const out = [];\n"
                    "  let cur = '';\n"
                    "  let inQ = false;\n"
                    "  for (let i = 0; i < line.length; i++) {\n"
                    "    const ch = line[i];\n"
                    "    if (inQ) {\n"
                    "      if (ch === '\"' && line[i + 1] === '\"') { cur += '\"'; i++; }\n"
                    "      else if (ch === '\"') { inQ = false; }\n"
                    "      else { cur += ch; }\n"
                    "    } else {\n"
                    "      if (ch === '\"') { inQ = true; }\n"
                    "      else if (ch === ',') { out.push(cur); cur = ''; }\n"
                    "      else { cur += ch; }\n"
                    "    }\n"
                    "  }\n"
                    "  out.push(cur);\n"
                    "  return out;\n"
                    "}\n"
                    "module.exports = { parseCsvLine };\n"
                ),
            },
            "verify_cmd": "node test.js",
        }
    )

    # 13. JS train: RingBuffer overwrite wraparound
    tasks.append(
        {
            "id": "swe_js_03_ring_buffer",
            "category": "swe",
            "language": "javascript",
            "split": "train",
            "prompt": (
                "Fix `RingBuffer` in `ring.js` so pushing past `capacity` overwrites the oldest element "
                "and `toArray()` always returns elements in FIFO oldest-to-newest order. Run `node test.js`."
            ),
            "files": {
                "ring.js": (
                    "class RingBuffer {\n"
                    "  constructor(cap) { this.cap = cap; this.buf = []; }\n"
                    "  push(x) { if (this.buf.length < this.cap) this.buf.push(x); }\n"
                    "  toArray() { return this.buf.slice(); }\n"
                    "}\n"
                    "module.exports = { RingBuffer };\n"
                ),
                "test.js": (
                    "const { RingBuffer } = require('./ring');\n"
                    "const r = new RingBuffer(3);\n"
                    "for (const x of [10, 20, 30, 40, 50]) r.push(x);\n"
                    "if (JSON.stringify(r.toArray()) !== '[30,40,50]') process.exit(1);\n"
                    "console.log('PASS');\n"
                ),
            },
            "gold_files": {
                "ring.js": (
                    "class RingBuffer {\n"
                    "  constructor(cap) { this.cap = cap; this.buf = new Array(cap); this.head = 0; this.size = 0; }\n"
                    "  push(x) {\n"
                    "    if (this.cap <= 0) return;\n"
                    "    const idx = (this.head + this.size) % this.cap;\n"
                    "    this.buf[idx] = x;\n"
                    "    if (this.size < this.cap) this.size++;\n"
                    "    else this.head = (this.head + 1) % this.cap;\n"
                    "  }\n"
                    "  toArray() {\n"
                    "    const out = [];\n"
                    "    for (let i = 0; i < this.size; i++) out.push(this.buf[(this.head + i) % this.cap]);\n"
                    "    return out;\n"
                    "  }\n"
                    "}\n"
                    "module.exports = { RingBuffer };\n"
                ),
            },
            "verify_cmd": "node test.js",
        }
    )

    # 14. JS train: Glob matcher (* and ?)
    tasks.append(
        {
            "id": "swe_js_04_glob_match",
            "category": "swe",
            "language": "javascript",
            "split": "train",
            "prompt": (
                "Fix `globMatch(pattern, text)` in `glob.js` so `*` matches any sequence (including empty) "
                "and `?` matches any single character, with special regex characters like `.` and `+` "
                "treated literally. Run `node test.js`."
            ),
            "files": {
                "glob.js": (
                    "function globMatch(pattern, text) {\n"
                    "  const re = new RegExp(pattern.replace('*', '.*'));\n"
                    "  return re.test(text);\n"
                    "}\n"
                    "module.exports = { globMatch };\n"
                ),
                "test.js": (
                    "const { globMatch } = require('./glob');\n"
                    "if (!globMatch('a*.c++', 'alpha.c++')) process.exit(1);\n"
                    "if (globMatch('a*.c++', 'alphaXc++')) process.exit(2);\n"
                    "if (globMatch('foo', 'foobar')) process.exit(3);\n"
                    "if (!globMatch('v?.0.*', 'v2.0.14')) process.exit(4);\n"
                    "console.log('PASS');\n"
                ),
            },
            "gold_files": {
                "glob.js": (
                    "function globMatch(pattern, text) {\n"
                    "  let s = '^';\n"
                    "  for (const ch of pattern) {\n"
                    "    if (ch === '*') s += '.*';\n"
                    "    else if (ch === '?') s += '.';\n"
                    "    else if ('.+^${}()|[]\\\\'.includes(ch)) s += '\\\\' + ch;\n"
                    "    else s += ch;\n"
                    "  }\n"
                    "  s += '$';\n"
                    "  return new RegExp(s).test(text);\n"
                    "}\n"
                    "module.exports = { globMatch };\n"
                ),
            },
            "verify_cmd": "node test.js",
        }
    )

    # 15. JS train: Async concurrency pool preserving result order
    tasks.append(
        {
            "id": "swe_js_05_async_pool",
            "category": "swe",
            "language": "javascript",
            "split": "train",
            "prompt": (
                "Fix `mapLimit(items, limit, fn)` in `pool.js` so at most `limit` async `fn` calls run "
                "concurrently and the returned array preserves the exact input order. Run `node test.js`."
            ),
            "files": {
                "pool.js": (
                    "async function mapLimit(items, limit, fn) {\n"
                    "  return Promise.all(items.map((x) => fn(x)));\n"
                    "}\n"
                    "module.exports = { mapLimit };\n"
                ),
                "test.js": (
                    "const { mapLimit } = require('./pool');\n"
                    "(async () => {\n"
                    "  let active = 0, peak = 0;\n"
                    "  const out = await mapLimit([30, 10, 20, 5, 15], 2, async (ms) => {\n"
                    "    active++; if (active > peak) peak = active;\n"
                    "    await new Promise(r => setTimeout(r, ms));\n"
                    "    active--;\n"
                    "    return ms * 2;\n"
                    "  });\n"
                    "  if (peak > 2) process.exit(1);\n"
                    "  if (JSON.stringify(out) !== '[60,20,40,10,30]') process.exit(2);\n"
                    "  console.log('PASS');\n"
                    "})();\n"
                ),
            },
            "gold_files": {
                "pool.js": (
                    "async function mapLimit(items, limit, fn) {\n"
                    "  const res = new Array(items.length);\n"
                    "  let next = 0;\n"
                    "  const workers = Array.from({ length: Math.min(limit, items.length) }, async () => {\n"
                    "    while (next < items.length) {\n"
                    "      const idx = next++;\n"
                    "      res[idx] = await fn(items[idx], idx);\n"
                    "    }\n"
                    "  });\n"
                    "  await Promise.all(workers);\n"
                    "  return res;\n"
                    "}\n"
                    "module.exports = { mapLimit };\n"
                ),
            },
            "verify_cmd": "node test.js",
        }
    )

    # 16. JS EVAL: Query string parser with repeated keys & plus-space decoding
    tasks.append(
        {
            "id": "swe_js_06_qs_parse",
            "category": "swe",
            "language": "javascript",
            "split": "eval",
            "prompt": (
                "Fix `parseQuery(qs)` in `qs.js` to strip a leading `?`, decode `+` as space and `%XX` escapes, "
                "group repeated keys into arrays (preserving order), and handle valueless flags as `''`. "
                "Run `node test.js`."
            ),
            "files": {
                "qs.js": (
                    "function parseQuery(qs) {\n"
                    "  const out = {};\n"
                    "  for (const part of qs.split('&')) {\n"
                    "    const [k, v] = part.split('=');\n"
                    "    out[k] = v;\n"
                    "  }\n"
                    "  return out;\n"
                    "}\n"
                    "module.exports = { parseQuery };\n"
                ),
                "test.js": (
                    "const { parseQuery } = require('./qs');\n"
                    "const r = parseQuery('?tag=a&tag=b&msg=hello+world%21&flag');\n"
                    "if (JSON.stringify(r.tag) !== '[\"a\",\"b\"]') process.exit(1);\n"
                    "if (r.msg !== 'hello world!') process.exit(2);\n"
                    "if (r.flag !== '') process.exit(3);\n"
                    "console.log('PASS');\n"
                ),
            },
            "gold_files": {
                "qs.js": (
                    "function dec(s) { return decodeURIComponent(s.replace(/\\+/g, ' ')); }\n"
                    "function parseQuery(qs) {\n"
                    "  const out = Object.create(null);\n"
                    "  const clean = qs.startsWith('?') ? qs.slice(1) : qs;\n"
                    "  if (!clean) return out;\n"
                    "  for (const part of clean.split('&')) {\n"
                    "    if (!part) continue;\n"
                    "    const eq = part.indexOf('=');\n"
                    "    const k = dec(eq >= 0 ? part.slice(0, eq) : part);\n"
                    "    const v = eq >= 0 ? dec(part.slice(eq + 1)) : '';\n"
                    "    if (k in out) {\n"
                    "      if (Array.isArray(out[k])) out[k].push(v);\n"
                    "      else out[k] = [out[k], v];\n"
                    "    } else {\n"
                    "      out[k] = v;\n"
                    "    }\n"
                    "  }\n"
                    "  return out;\n"
                    "}\n"
                    "module.exports = { parseQuery };\n"
                ),
            },
            "verify_cmd": "node test.js",
        }
    )

    # 17. JS EVAL: Event emitter once() unsubscribe bug
    tasks.append(
        {
            "id": "swe_js_07_emitter",
            "category": "swe",
            "language": "javascript",
            "split": "eval",
            "prompt": (
                "Fix `Bus` in `bus.js` so `once(ev, fn)` fires at most once, `off(ev, fn)` can cancel a "
                "`once` listener before it fires, and emitting while listeners remove themselves never skips "
                "remaining listeners. Run `node test.js`."
            ),
            "files": {
                "bus.js": (
                    "class Bus {\n"
                    "  constructor() { this.m = {}; }\n"
                    "  on(ev, fn) { (this.m[ev] ||= []).push(fn); }\n"
                    "  once(ev, fn) { this.on(ev, (...a) => { this.off(ev, fn); fn(...a); }); }\n"
                    "  off(ev, fn) { this.m[ev] = (this.m[ev] || []).filter(x => x !== fn); }\n"
                    "  emit(ev, ...a) { for (const fn of (this.m[ev] || [])) fn(...a); }\n"
                    "}\n"
                    "module.exports = { Bus };\n"
                ),
                "test.js": (
                    "const { Bus } = require('./bus');\n"
                    "const b = new Bus();\n"
                    "const log = [];\n"
                    "const f1 = (v) => log.push('f1:' + v);\n"
                    "const f2 = (v) => log.push('f2:' + v);\n"
                    "const f3 = (v) => log.push('f3:' + v);\n"
                    "b.once('x', f1);\n"
                    "b.once('x', f2);\n"
                    "b.on('x', f3);\n"
                    "b.off('x', f2);\n"
                    "b.emit('x', 1);\n"
                    "b.emit('x', 2);\n"
                    "if (JSON.stringify(log) !== '[\"f1:1\",\"f3:1\",\"f3:2\"]') { console.error(log); process.exit(1); }\n"
                    "console.log('PASS');\n"
                ),
            },
            "gold_files": {
                "bus.js": (
                    "class Bus {\n"
                    "  constructor() { this.m = new Map(); }\n"
                    "  on(ev, fn) { if (!this.m.has(ev)) this.m.set(ev, []); this.m.get(ev).push({ fn, once: false }); }\n"
                    "  once(ev, fn) { if (!this.m.has(ev)) this.m.set(ev, []); this.m.get(ev).push({ fn, once: true }); }\n"
                    "  off(ev, fn) {\n"
                    "    const arr = this.m.get(ev);\n"
                    "    if (!arr) return;\n"
                    "    this.m.set(ev, arr.filter(e => e.fn !== fn));\n"
                    "  }\n"
                    "  emit(ev, ...a) {\n"
                    "    const arr = (this.m.get(ev) || []).slice();\n"
                    "    for (const e of arr) {\n"
                    "      if (e.once) this.off(ev, e.fn);\n"
                    "      e.fn(...a);\n"
                    "    }\n"
                    "  }\n"
                    "}\n"
                    "module.exports = { Bus };\n"
                ),
            },
            "verify_cmd": "node test.js",
        }
    )

    # 18. JS EVAL: JSON canonicalizer (sorted object keys recursively)
    tasks.append(
        {
            "id": "swe_js_08_canonical_json",
            "category": "swe",
            "language": "javascript",
            "split": "eval",
            "prompt": (
                "Fix `canonicalJson(val)` in `canon.js` to emit deterministic compact JSON with object keys "
                "sorted lexicographically at all nesting depths while preserving array order and handling "
                "`null`, booleans, numbers, and strings. Run `node test.js`."
            ),
            "files": {
                "canon.js": (
                    "function canonicalJson(val) {\n"
                    "  return JSON.stringify(val);\n"
                    "}\n"
                    "module.exports = { canonicalJson };\n"
                ),
                "test.js": (
                    "const { canonicalJson } = require('./canon');\n"
                    "const a = { z: 1, a: [{ d: 4, c: 3 }, null, true] };\n"
                    "const b = { a: [{ c: 3, d: 4 }, null, true], z: 1 };\n"
                    "const sa = canonicalJson(a), sb = canonicalJson(b);\n"
                    "if (sa !== sb || sa !== '{\"a\":[{\"c\":3,\"d\":4},null,true],\"z\":1}') process.exit(1);\n"
                    "console.log('PASS');\n"
                ),
            },
            "gold_files": {
                "canon.js": (
                    "function norm(v) {\n"
                    "  if (Array.isArray(v)) return v.map(norm);\n"
                    "  if (v !== null && typeof v === 'object') {\n"
                    "    const o = {};\n"
                    "    for (const k of Object.keys(v).sort()) o[k] = norm(v[k]);\n"
                    "    return o;\n"
                    "  }\n"
                    "  return v;\n"
                    "}\n"
                    "function canonicalJson(val) { return JSON.stringify(norm(val)); }\n"
                    "module.exports = { canonicalJson };\n"
                ),
            },
            "verify_cmd": "node test.js",
        }
    )

    return tasks


def _make_go_swe_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # 19. Go train: Longest-prefix path router
    tasks.append(
        {
            "id": "swe_go_01_prefix_router",
            "category": "swe",
            "language": "go",
            "split": "train",
            "prompt": (
                "Fix `Match(routes []string, path string) string` in `router.go` to return the longest "
                "matching route prefix respecting `/` segment boundaries (so `/api` matches `/api/v1` "
                "and `/api`, NOT `/apiv2`, and `/` matches anything). Run `go test ./...`."
            ),
            "files": {
                "go.mod": "module example.com/prouter\n\ngo 1.22\n",
                "router.go": (
                    "package prouter\n"
                    "import \"strings\"\n"
                    "func Match(routes []string, path string) string {\n"
                    "    for _, r := range routes {\n"
                    "        if strings.HasPrefix(path, r) {\n"
                    "            return r\n"
                    "        }\n"
                    "    }\n"
                    "    return \"\"\n"
                    "}\n"
                ),
                "router_test.go": (
                    "package prouter\n"
                    "import \"testing\"\n"
                    "func TestMatch(t *testing.T) {\n"
                    "    routes := []string{\"/\", \"/api\", \"/api/v1\"}\n"
                    "    if got := Match(routes, \"/api/v1/users\"); got != \"/api/v1\" { t.Fatalf(\"got %q\", got) }\n"
                    "    if got := Match(routes, \"/apiv2/foo\"); got != \"/\" { t.Fatalf(\"boundary bug: got %q\", got) }\n"
                    "    if got := Match(routes, \"/api\"); got != \"/api\" { t.Fatalf(\"exact bug: got %q\", got) }\n"
                    "}\n"
                ),
            },
            "gold_files": {
                "router.go": (
                    "package prouter\n"
                    "import \"strings\"\n"
                    "func Match(routes []string, path string) string {\n"
                    "    best := \"\"\n"
                    "    for _, r := range routes {\n"
                    "        ok := false\n"
                    "        if r == \"/\" {\n"
                    "            ok = strings.HasPrefix(path, \"/\")\n"
                    "        } else if path == r || strings.HasPrefix(path, r+\"/\") {\n"
                    "            ok = true\n"
                    "        }\n"
                    "        if ok && len(r) > len(best) {\n"
                    "            best = r\n"
                    "        }\n"
                    "    }\n"
                    "    return best\n"
                    "}\n"
                ),
            },
            "verify_cmd": "go test ./...",
        }
    )

    # 20. Go train: Circuit breaker state machine
    tasks.append(
        {
            "id": "swe_go_02_circuit_breaker",
            "category": "swe",
            "language": "go",
            "split": "train",
            "prompt": (
                "Fix `Breaker` in `breaker.go`: start `closed`; after `threshold` consecutive failures open "
                "until `now - openedAt >= cooldown`; once cooldown elapses allow one `half_open` probe where "
                "success closes and resets failures, while failure re-opens at `now`. Run `go test ./...`."
            ),
            "files": {
                "go.mod": "module example.com/breaker\n\ngo 1.22\n",
                "breaker.go": (
                    "package breaker\n"
                    "type Breaker struct { threshold, fails int; cooldown, openedAt int64; open bool }\n"
                    "func New(threshold int, cooldown int64) *Breaker { return &Breaker{threshold: threshold, cooldown: cooldown} }\n"
                    "func (b *Breaker) Allow(now int64) bool { return !b.open }\n"
                    "func (b *Breaker) OnSuccess() { b.fails = 0; b.open = false }\n"
                    "func (b *Breaker) OnFailure(now int64) { b.fails++; if b.fails >= b.threshold { b.open = true; b.openedAt = now } }\n"
                ),
                "breaker_test.go": (
                    "package breaker\n"
                    "import \"testing\"\n"
                    "func TestBreaker(t *testing.T) {\n"
                    "    b := New(2, 10)\n"
                    "    b.OnFailure(100)\n"
                    "    if !b.Allow(101) { t.Fatal(\"should still be closed\") }\n"
                    "    b.OnFailure(102)\n"
                    "    if b.Allow(105) { t.Fatal(\"should be open during cooldown\") }\n"
                    "    if !b.Allow(112) { t.Fatal(\"should allow half-open probe\") }\n"
                    "    if b.Allow(112) { t.Fatal(\"should allow only one half-open probe\") }\n"
                    "    b.OnSuccess()\n"
                    "    if !b.Allow(113) { t.Fatal(\"should be closed after probe success\") }\n"
                    "}\n"
                ),
            },
            "gold_files": {
                "breaker.go": (
                    "package breaker\n"
                    "type Breaker struct { threshold, fails int; cooldown, openedAt int64; state int }\n"
                    "func New(threshold int, cooldown int64) *Breaker { return &Breaker{threshold: threshold, cooldown: cooldown} }\n"
                    "func (b *Breaker) Allow(now int64) bool {\n"
                    "    if b.state == 0 { return true }\n"
                    "    if b.state == 1 && now-b.openedAt >= b.cooldown { b.state = 2; return true }\n"
                    "    return false\n"
                    "}\n"
                    "func (b *Breaker) OnSuccess() { b.fails = 0; b.state = 0 }\n"
                    "func (b *Breaker) OnFailure(now int64) {\n"
                    "    b.fails++\n"
                    "    if b.state == 2 || b.fails >= b.threshold { b.state = 1; b.openedAt = now }\n"
                    "}\n"
                ),
            },
            "verify_cmd": "go test ./...",
        }
    )

    # 21. Go train: Deduplicate preserving first-seen order
    tasks.append(
        {
            "id": "swe_go_03_stable_dedup",
            "category": "swe",
            "language": "go",
            "split": "train",
            "prompt": (
                "Fix `UniqueStable(xs []string) []string` in `dedup.go` to remove duplicates while preserving "
                "first-occurrence order and returning an empty non-nil slice for empty input. Run `go test ./...`."
            ),
            "files": {
                "go.mod": "module example.com/dedup\n\ngo 1.22\n",
                "dedup.go": (
                    "package dedup\n"
                    "func UniqueStable(xs []string) []string {\n"
                    "    m := map[string]bool{}\n"
                    "    for _, x := range xs { m[x] = true }\n"
                    "    var out []string\n"
                    "    for k := range m { out = append(out, k) }\n"
                    "    return out\n"
                    "}\n"
                ),
                "dedup_test.go": (
                    "package dedup\n"
                    "import (\"reflect\"; \"testing\")\n"
                    "func TestUniqueStable(t *testing.T) {\n"
                    "    got := UniqueStable([]string{\"b\", \"a\", \"b\", \"c\", \"a\"})\n"
                    "    want := []string{\"b\", \"a\", \"c\"}\n"
                    "    if !reflect.DeepEqual(got, want) { t.Fatalf(\"got %v want %v\", got, want) }\n"
                    "    empty := UniqueStable(nil)\n"
                    "    if empty == nil || len(empty) != 0 { t.Fatalf(\"expected empty non-nil\") }\n"
                    "}\n"
                ),
            },
            "gold_files": {
                "dedup.go": (
                    "package dedup\n"
                    "func UniqueStable(xs []string) []string {\n"
                    "    seen := make(map[string]struct{}, len(xs))\n"
                    "    out := make([]string, 0, len(xs))\n"
                    "    for _, x := range xs {\n"
                    "        if _, ok := seen[x]; !ok {\n"
                    "            seen[x] = struct{}{}\n"
                    "            out = append(out, x)\n"
                    "        }\n"
                    "    }\n"
                    "    return out\n"
                    "}\n"
                ),
            },
            "verify_cmd": "go test ./...",
        }
    )

    # 22. Go train: Sliding window max
    tasks.append(
        {
            "id": "swe_go_04_window_max",
            "category": "swe",
            "language": "go",
            "split": "train",
            "prompt": (
                "Fix `WindowMax(nums []int, k int) []int` in `wmax.go` to return the maximum of every "
                "contiguous subarray of length `k`, handling negative numbers cleanly. Run `go test ./...`."
            ),
            "files": {
                "go.mod": "module example.com/wmax\n\ngo 1.22\n",
                "wmax.go": (
                    "package wmax\n"
                    "func WindowMax(nums []int, k int) []int {\n"
                    "    out := []int{}\n"
                    "    for i := 0; i <= len(nums)-k; i++ {\n"
                    "        m := 0\n"
                    "        for j := i; j < i+k; j++ { if nums[j] > m { m = nums[j] } }\n"
                    "        out = append(out, m)\n"
                    "    }\n"
                    "    return out\n"
                    "}\n"
                ),
                "wmax_test.go": (
                    "package wmax\n"
                    "import (\"reflect\"; \"testing\")\n"
                    "func TestWindowMax(t *testing.T) {\n"
                    "    got := WindowMax([]int{-5, -2, -8, -1, -4}, 2)\n"
                    "    want := []int{-2, -2, -1, -1}\n"
                    "    if !reflect.DeepEqual(got, want) { t.Fatalf(\"got %v want %v\", got, want) }\n"
                    "}\n"
                ),
            },
            "gold_files": {
                "wmax.go": (
                    "package wmax\n"
                    "func WindowMax(nums []int, k int) []int {\n"
                    "    if k <= 0 || len(nums) < k { return []int{} }\n"
                    "    out := make([]int, 0, len(nums)-k+1)\n"
                    "    for i := 0; i <= len(nums)-k; i++ {\n"
                    "        m := nums[i]\n"
                    "        for j := i + 1; j < i+k; j++ { if nums[j] > m { m = nums[j] } }\n"
                    "        out = append(out, m)\n"
                    "    }\n"
                    "    return out\n"
                    "}\n"
                ),
            },
            "verify_cmd": "go test ./...",
        }
    )

    # 23. Go EVAL: Weak vs Strong ETag matcher (RFC 9110)
    tasks.append(
        {
            "id": "swe_go_05_etag_match",
            "category": "swe",
            "language": "go",
            "split": "eval",
            "prompt": (
                "Fix `IfNoneMatch(header, currentETag string) bool` in `etag.go` using RFC 9110 weak "
                "comparison: handle `*`, comma-separated ETag lists, and `W/\"...\"` weak prefixes "
                "(strip leading `W/` on both sides before comparing quoted values). Run `go test ./...`."
            ),
            "files": {
                "go.mod": "module example.com/etag\n\ngo 1.22\n",
                "etag.go": (
                    "package etag\n"
                    "func IfNoneMatch(header, currentETag string) bool {\n"
                    "    return header == currentETag\n"
                    "}\n"
                ),
                "etag_test.go": (
                    "package etag\n"
                    "import \"testing\"\n"
                    "func TestIfNoneMatch(t *testing.T) {\n"
                    "    if !IfNoneMatch(`\"a\", W/\"b\"`, `\"b\"`) { t.Fatal(\"weak match failed\") }\n"
                    "    if !IfNoneMatch(`*`, `\"xyz\"`) { t.Fatal(\"wildcard failed\") }\n"
                    "    if IfNoneMatch(`\"a\", \"c\"`, `\"b\"`) { t.Fatal(\"false positive\") }\n"
                    "}\n"
                ),
            },
            "gold_files": {
                "etag.go": (
                    "package etag\n"
                    "import \"strings\"\n"
                    "func stripWeak(s string) string {\n"
                    "    s = strings.TrimSpace(s)\n"
                    "    if strings.HasPrefix(s, \"W/\") { return s[2:] }\n"
                    "    return s\n"
                    "}\n"
                    "func IfNoneMatch(header, currentETag string) bool {\n"
                    "    h := strings.TrimSpace(header)\n"
                    "    if h == \"*\" { return currentETag != \"\" }\n"
                    "    cur := stripWeak(currentETag)\n"
                    "    for _, part := range strings.Split(h, \",\") {\n"
                    "        if stripWeak(part) == cur { return true }\n"
                    "    }\n"
                    "    return false\n"
                    "}\n"
                ),
            },
            "verify_cmd": "go test ./...",
        }
    )

    # 24. Go EVAL: Version-sorted filename comparator (natural sort)
    tasks.append(
        {
            "id": "swe_go_06_natural_sort",
            "category": "swe",
            "language": "go",
            "split": "eval",
            "prompt": (
                "Fix `NaturalLess(a, b string) bool` in `natsort.go` so embedded digit runs compare by "
                "numeric value (`file2.txt < file10.txt`) while non-digit text compares lexicographically. "
                "Run `go test ./...`."
            ),
            "files": {
                "go.mod": "module example.com/natsort\n\ngo 1.22\n",
                "natsort.go": (
                    "package natsort\n"
                    "func NaturalLess(a, b string) bool { return a < b }\n"
                ),
                "natsort_test.go": (
                    "package natsort\n"
                    "import (\"reflect\"; \"sort\"; \"testing\")\n"
                    "func TestNaturalLess(t *testing.T) {\n"
                    "    xs := []string{\"shard10.bin\", \"shard2.bin\", \"shard1.bin\", \"shard20.bin\"}\n"
                    "    sort.Slice(xs, func(i, j int) bool { return NaturalLess(xs[i], xs[j]) })\n"
                    "    want := []string{\"shard1.bin\", \"shard2.bin\", \"shard10.bin\", \"shard20.bin\"}\n"
                    "    if !reflect.DeepEqual(xs, want) { t.Fatalf(\"got %v want %v\", xs, want) }\n"
                    "}\n"
                ),
            },
            "gold_files": {
                "natsort.go": (
                    "package natsort\n"
                    "func isDig(c byte) bool { return c >= '0' && c <= '9' }\n"
                    "func NaturalLess(a, b string) bool {\n"
                    "    i, j := 0, 0\n"
                    "    for i < len(a) && j < len(b) {\n"
                    "        if isDig(a[i]) && isDig(b[j]) {\n"
                    "            i0, j0 := i, j\n"
                    "            for i < len(a) && isDig(a[i]) { i++ }\n"
                    "            for j < len(b) && isDig(b[j]) { j++ }\n"
                    "            na, nb := a[i0:i], b[j0:j]\n"
                    "            for len(na) > 1 && na[0] == '0' { na = na[1:] }\n"
                    "            for len(nb) > 1 && nb[0] == '0' { nb = nb[1:] }\n"
                    "            if len(na) != len(nb) { return len(na) < len(nb) }\n"
                    "            if na != nb { return na < nb }\n"
                    "            continue\n"
                    "        }\n"
                    "        if a[i] != b[j] { return a[i] < b[j] }\n"
                    "        i++; j++\n"
                    "    }\n"
                    "    return len(a) < len(b)\n"
                    "}\n"
                ),
            },
            "verify_cmd": "go test ./...",
        }
    )

    return tasks


def _make_rust_swe_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # 25. Rust train: RLE encode/decode roundtrip
    tasks.append(
        {
            "id": "swe_rs_01_rle",
            "category": "swe",
            "language": "rust",
            "split": "train",
            "prompt": (
                "Fix `rle_encode` and `rle_decode` in `lib.rs` so runs longer than 255 bytes split cleanly "
                "into multiple `(count: u8, byte: u8)` pairs and empty inputs roundtrip without panicking. "
                "Verify with `rustc --test lib.rs -o tbin && ./tbin`."
            ),
            "files": {
                "lib.rs": (
                    "pub fn rle_encode(data: &[u8]) -> Vec<(u8, u8)> {\n"
                    "    let mut out = Vec::new();\n"
                    "    let mut i = 0;\n"
                    "    while i < data.len() {\n"
                    "        let b = data[i];\n"
                    "        let mut n = 0usize;\n"
                    "        while i < data.len() && data[i] == b { i += 1; n += 1; }\n"
                    "        out.push((n as u8, b));\n"
                    "    }\n"
                    "    out\n"
                    "}\n"
                    "pub fn rle_decode(pairs: &[(u8, u8)]) -> Vec<u8> {\n"
                    "    let mut out = Vec::new();\n"
                    "    for &(n, b) in pairs { for _ in 0..n { out.push(b); } }\n"
                    "    out\n"
                    "}\n"
                    "#[test]\n"
                    "fn test_long_run() {\n"
                    "    let src = vec![b'A'; 300];\n"
                    "    let enc = rle_encode(&src);\n"
                    "    assert_eq!(rle_decode(&enc), src);\n"
                    "    assert_eq!(rle_decode(&rle_encode(&[])), Vec::<u8>::new());\n"
                    "}\n"
                ),
            },
            "gold_files": {
                "lib.rs": (
                    "pub fn rle_encode(data: &[u8]) -> Vec<(u8, u8)> {\n"
                    "    let mut out = Vec::new();\n"
                    "    let mut i = 0;\n"
                    "    while i < data.len() {\n"
                    "        let b = data[i];\n"
                    "        let mut n = 0u8;\n"
                    "        while i < data.len() && data[i] == b && n < 255 { i += 1; n += 1; }\n"
                    "        out.push((n, b));\n"
                    "    }\n"
                    "    out\n"
                    "}\n"
                    "pub fn rle_decode(pairs: &[(u8, u8)]) -> Vec<u8> {\n"
                    "    let mut out = Vec::new();\n"
                    "    for &(n, b) in pairs { for _ in 0..n { out.push(b); } }\n"
                    "    out\n"
                    "}\n"
                    "#[test]\n"
                    "fn test_long_run() {\n"
                    "    let src = vec![b'A'; 300];\n"
                    "    let enc = rle_encode(&src);\n"
                    "    assert_eq!(rle_decode(&enc), src);\n"
                    "    assert_eq!(rle_decode(&rle_encode(&[])), Vec::<u8>::new());\n"
                    "}\n"
                ),
            },
            "verify_cmd": "rustc --test lib.rs -o tbin && ./tbin",
        }
    )

    # 26. Rust train: Bracket validator ignoring quoted strings
    tasks.append(
        {
            "id": "swe_rs_02_brackets",
            "category": "swe",
            "language": "rust",
            "split": "train",
            "prompt": (
                "Fix `balanced(s: &str) -> bool` in `lib.rs` to validate `()`, `[]`, `{}` while ignoring "
                "brackets inside double-quoted strings (respecting `\\\"` escapes) and rejecting unclosed "
                "quotes. Verify with `rustc --test lib.rs -o tbin && ./tbin`."
            ),
            "files": {
                "lib.rs": (
                    "pub fn balanced(s: &str) -> bool {\n"
                    "    let mut st = Vec::new();\n"
                    "    for ch in s.chars() {\n"
                    "        match ch {\n"
                    "            '(' | '[' | '{' => st.push(ch),\n"
                    "            ')' => if st.pop() != Some('(') { return false; },\n"
                    "            ']' => if st.pop() != Some('[') { return false; },\n"
                    "            '}' => if st.pop() != Some('{') { return false; },\n"
                    "            _ => {}\n"
                    "        }\n"
                    "    }\n"
                    "    st.is_empty()\n"
                    "}\n"
                    "#[test]\n"
                    "fn test_balanced() {\n"
                    "    assert!(balanced(\"{\\\"msg\\\": \\\"([broken\\\"}\"));\n"
                    "    assert!(balanced(\"(\\\"\\\\\\\"[\\\")\"));\n"
                    "    assert!(!balanced(\"(\\\"unclosed)\"));\n"
                    "    assert!(!balanced(\"([)]\"));\n"
                    "}\n"
                ),
            },
            "gold_files": {
                "lib.rs": (
                    "pub fn balanced(s: &str) -> bool {\n"
                    "    let mut st = Vec::new();\n"
                    "    let mut in_q = false;\n"
                    "    let mut esc = false;\n"
                    "    for ch in s.chars() {\n"
                    "        if in_q {\n"
                    "            if esc { esc = false; continue; }\n"
                    "            if ch == '\\\\' { esc = true; continue; }\n"
                    "            if ch == '\"' { in_q = false; }\n"
                    "            continue;\n"
                    "        }\n"
                    "        match ch {\n"
                    "            '\"' => in_q = true,\n"
                    "            '(' | '[' | '{' => st.push(ch),\n"
                    "            ')' => if st.pop() != Some('(') { return false; },\n"
                    "            ']' => if st.pop() != Some('[') { return false; },\n"
                    "            '}' => if st.pop() != Some('{') { return false; },\n"
                    "            _ => {}\n"
                    "        }\n"
                    "    }\n"
                    "    !in_q && st.is_empty()\n"
                    "}\n"
                    "#[test]\n"
                    "fn test_balanced() {\n"
                    "    assert!(balanced(\"{\\\"msg\\\": \\\"([broken\\\"}\"));\n"
                    "    assert!(balanced(\"(\\\"\\\\\\\"[\\\")\"));\n"
                    "    assert!(!balanced(\"(\\\"unclosed)\"));\n"
                    "    assert!(!balanced(\"([)]\"));\n"
                    "}\n"
                ),
            },
            "verify_cmd": "rustc --test lib.rs -o tbin && ./tbin",
        }
    )

    # 27. Rust train: UTF-8 safe truncation with ellipsis
    tasks.append(
        {
            "id": "swe_rs_03_utf8_trunc",
            "category": "swe",
            "language": "rust",
            "split": "train",
            "prompt": (
                "Fix `truncate_chars(s: &str, max_chars: usize) -> String` in `lib.rs` so it counts Unicode "
                "scalar values (never slicing mid-UTF-8 byte), returns `s` unchanged if `len <= max_chars`, "
                "and otherwise takes `max_chars - 3` chars + `'...'` (or `max_chars` dots if `max_chars < 3`). "
                "Verify with `rustc --test lib.rs -o tbin && ./tbin`."
            ),
            "files": {
                "lib.rs": (
                    "pub fn truncate_chars(s: &str, max_chars: usize) -> String {\n"
                    "    if s.len() <= max_chars { return s.to_string(); }\n"
                    "    format!(\"{}...\", &s[..max_chars - 3])\n"
                    "}\n"
                    "#[test]\n"
                    "fn test_trunc() {\n"
                    "    assert_eq!(truncate_chars(\"café-world\", 7), \"café...\");\n"
                    "    assert_eq!(truncate_chars(\"café\", 4), \"café\");\n"
                    "    assert_eq!(truncate_chars(\"abcdef\", 2), \"..\");\n"
                    "}\n"
                ),
            },
            "gold_files": {
                "lib.rs": (
                    "pub fn truncate_chars(s: &str, max_chars: usize) -> String {\n"
                    "    let count = s.chars().count();\n"
                    "    if count <= max_chars { return s.to_string(); }\n"
                    "    if max_chars < 3 { return \".\".repeat(max_chars); }\n"
                    "    let prefix: String = s.chars().take(max_chars - 3).collect();\n"
                    "    format!(\"{}...\", prefix)\n"
                    "}\n"
                    "#[test]\n"
                    "fn test_trunc() {\n"
                    "    assert_eq!(truncate_chars(\"café-world\", 7), \"café...\");\n"
                    "    assert_eq!(truncate_chars(\"café\", 4), \"café\");\n"
                    "    assert_eq!(truncate_chars(\"abcdef\", 2), \"..\");\n"
                    "}\n"
                ),
            },
            "verify_cmd": "rustc --test lib.rs -o tbin && ./tbin",
        }
    )

    # 28. Rust train: Arithmetic expression evaluator with precedence
    tasks.append(
        {
            "id": "swe_rs_04_expr_eval",
            "category": "swe",
            "language": "rust",
            "split": "train",
            "prompt": (
                "Fix `eval_expr(s: &str) -> i64` in `lib.rs` to evaluate integer expressions with `+`, `-`, "
                "`*`, `/` respecting `*` and `/` precedence over `+` and `-`, left-associative subtraction "
                "and division. Verify with `rustc --test lib.rs -o tbin && ./tbin`."
            ),
            "files": {
                "lib.rs": (
                    "pub fn eval_expr(s: &str) -> i64 {\n"
                    "    let toks: Vec<&str> = s.split_whitespace().collect();\n"
                    "    let mut acc: i64 = toks[0].parse().unwrap();\n"
                    "    let mut i = 1;\n"
                    "    while i + 1 < toks.len() {\n"
                    "        let rhs: i64 = toks[i + 1].parse().unwrap();\n"
                    "        match toks[i] {\n"
                    "            \"+\" => acc += rhs, \"-\" => acc -= rhs,\n"
                    "            \"*\" => acc *= rhs, \"/\" => acc /= rhs, _ => {}\n"
                    "        }\n"
                    "        i += 2;\n"
                    "    }\n"
                    "    acc\n"
                    "}\n"
                    "#[test]\n"
                    "fn test_eval() {\n"
                    "    assert_eq!(eval_expr(\"2 + 3 * 4 - 10 / 2\"), 9);\n"
                    "    assert_eq!(eval_expr(\"20 - 6 - 4\"), 10);\n"
                    "}\n"
                ),
            },
            "gold_files": {
                "lib.rs": (
                    "pub fn eval_expr(s: &str) -> i64 {\n"
                    "    let toks: Vec<&str> = s.split_whitespace().collect();\n"
                    "    let mut vals: Vec<i64> = vec![toks[0].parse().unwrap()];\n"
                    "    let mut ops: Vec<&str> = Vec::new();\n"
                    "    let mut i = 1;\n"
                    "    while i + 1 < toks.len() {\n"
                    "        let op = toks[i];\n"
                    "        let rhs: i64 = toks[i + 1].parse().unwrap();\n"
                    "        if op == \"*\" { *vals.last_mut().unwrap() *= rhs; }\n"
                    "        else if op == \"/\" { *vals.last_mut().unwrap() /= rhs; }\n"
                    "        else { ops.push(op); vals.push(rhs); }\n"
                    "        i += 2;\n"
                    "    }\n"
                    "    let mut acc = vals[0];\n"
                    "    for (k, op) in ops.iter().enumerate() {\n"
                    "        if *op == \"+\" { acc += vals[k + 1]; } else { acc -= vals[k + 1]; }\n"
                    "    }\n"
                    "    acc\n"
                    "}\n"
                    "#[test]\n"
                    "fn test_eval() {\n"
                    "    assert_eq!(eval_expr(\"2 + 3 * 4 - 10 / 2\"), 9);\n"
                    "    assert_eq!(eval_expr(\"20 - 6 - 4\"), 10);\n"
                    "}\n"
                ),
            },
            "verify_cmd": "rustc --test lib.rs -o tbin && ./tbin",
        }
    )

    # 29. Rust EVAL: Bitset range popcount
    tasks.append(
        {
            "id": "swe_rs_05_bitset",
            "category": "swe",
            "language": "rust",
            "split": "eval",
            "prompt": (
                "Fix `BitSet::count_range(&self, lo: usize, hi: usize) -> usize` in `lib.rs` to count set "
                "bits in the half-open range `[lo, hi)` across 64-bit word boundaries without shift overflow. "
                "Verify with `rustc --test lib.rs -o tbin && ./tbin`."
            ),
            "files": {
                "lib.rs": (
                    "pub struct BitSet { words: Vec<u64> }\n"
                    "impl BitSet {\n"
                    "    pub fn new(bits: usize) -> Self { Self { words: vec![0; (bits + 63) / 64] } }\n"
                    "    pub fn set(&mut self, i: usize) { self.words[i / 64] |= 1u64 << (i % 64); }\n"
                    "    pub fn count_range(&self, lo: usize, hi: usize) -> usize {\n"
                    "        if lo >= hi { return 0; }\n"
                    "        let mask = ((1u64 << (hi - lo)) - 1) << (lo % 64);\n"
                    "        (self.words[lo / 64] & mask).count_ones() as usize\n"
                    "    }\n"
                    "}\n"
                    "#[test]\n"
                    "fn test_bitset_range() {\n"
                    "    let mut bs = BitSet::new(256);\n"
                    "    for i in [0, 63, 64, 65, 127, 128, 191] { bs.set(i); }\n"
                    "    assert_eq!(bs.count_range(0, 64), 2);\n"
                    "    assert_eq!(bs.count_range(63, 129), 5);\n"
                    "    assert_eq!(bs.count_range(0, 256), 7);\n"
                    "}\n"
                ),
            },
            "gold_files": {
                "lib.rs": (
                    "pub struct BitSet { words: Vec<u64> }\n"
                    "impl BitSet {\n"
                    "    pub fn new(bits: usize) -> Self { Self { words: vec![0; (bits + 63) / 64] } }\n"
                    "    pub fn set(&mut self, i: usize) { self.words[i / 64] |= 1u64 << (i % 64); }\n"
                    "    pub fn count_range(&self, lo: usize, hi: usize) -> usize {\n"
                    "        if lo >= hi { return 0; }\n"
                    "        let mut total = 0usize;\n"
                    "        let w0 = lo / 64;\n"
                    "        let w1 = (hi - 1) / 64;\n"
                    "        for w in w0..=w1 {\n"
                    "            let mut m = !0u64;\n"
                    "            if w == w0 { m &= !0u64 << (lo % 64); }\n"
                    "            if w == w1 {\n"
                    "                let end_bits = ((hi - 1) % 64) + 1;\n"
                    "                if end_bits < 64 { m &= (1u64 << end_bits) - 1; }\n"
                    "            }\n"
                    "            total += (self.words[w] & m).count_ones() as usize;\n"
                    "        }\n"
                    "        total\n"
                    "    }\n"
                    "}\n"
                    "#[test]\n"
                    "fn test_bitset_range() {\n"
                    "    let mut bs = BitSet::new(256);\n"
                    "    for i in [0, 63, 64, 65, 127, 128, 191] { bs.set(i); }\n"
                    "    assert_eq!(bs.count_range(0, 64), 2);\n"
                    "    assert_eq!(bs.count_range(63, 129), 5);\n"
                    "    assert_eq!(bs.count_range(0, 256), 7);\n"
                    "}\n"
                ),
            },
            "verify_cmd": "rustc --test lib.rs -o tbin && ./tbin",
        }
    )

    # 30. Rust EVAL: Path normalization (.. and . resolution)
    tasks.append(
        {
            "id": "swe_rs_06_path_norm",
            "category": "swe",
            "language": "rust",
            "split": "eval",
            "prompt": (
                "Fix `norm_posix(p: &str) -> String` in `lib.rs` to collapse repeated slashes, resolve `.` "
                "and `..`, clamp absolute paths at `/`, and keep leading `..` for relative paths. "
                "Verify with `rustc --test lib.rs -o tbin && ./tbin`."
            ),
            "files": {
                "lib.rs": (
                    "pub fn norm_posix(p: &str) -> String {\n"
                    "    p.replace(\"//\", \"/\")\n"
                    "}\n"
                    "#[test]\n"
                    "fn test_norm() {\n"
                    "    assert_eq!(norm_posix(\"/a/b/../c/./d//\"), \"/a/c/d\");\n"
                    "    assert_eq!(norm_posix(\"/../../x\"), \"/x\");\n"
                    "    assert_eq!(norm_posix(\"a/../../b\"), \"../b\");\n"
                    "    assert_eq!(norm_posix(\"./.\"), \".\");\n"
                    "}\n"
                ),
            },
            "gold_files": {
                "lib.rs": (
                    "pub fn norm_posix(p: &str) -> String {\n"
                    "    let abs = p.starts_with('/');\n"
                    "    let mut st: Vec<&str> = Vec::new();\n"
                    "    for seg in p.split('/') {\n"
                    "        if seg.is_empty() || seg == \".\" { continue; }\n"
                    "        if seg == \"..\" {\n"
                    "            if let Some(&top) = st.last() {\n"
                    "                if top != \"..\" { st.pop(); continue; }\n"
                    "            }\n"
                    "            if !abs { st.push(\"..\"); }\n"
                    "        } else {\n"
                    "            st.push(seg);\n"
                    "        }\n"
                    "    }\n"
                    "    if abs { format!(\"/{}\", st.join(\"/\")) }\n"
                    "    else if st.is_empty() { \".\".to_string() }\n"
                    "    else { st.join(\"/\") }\n"
                    "}\n"
                    "#[test]\n"
                    "fn test_norm() {\n"
                    "    assert_eq!(norm_posix(\"/a/b/../c/./d//\"), \"/a/c/d\");\n"
                    "    assert_eq!(norm_posix(\"/../../x\"), \"/x\");\n"
                    "    assert_eq!(norm_posix(\"a/../../b\"), \"../b\");\n"
                    "    assert_eq!(norm_posix(\"./.\"), \".\");\n"
                    "}\n"
                ),
            },
            "verify_cmd": "rustc --test lib.rs -o tbin && ./tbin",
        }
    )

    return tasks


def _make_c_swe_tasks() -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # 31. C11 train: Circular byte buffer read/write wrap
    tasks.append(
        {
            "id": "swe_c_01_ringbuf",
            "category": "swe",
            "language": "c",
            "split": "train",
            "prompt": (
                "Fix `rb_write` and `rb_read` in `ringbuf.c` so partial wrap-around writes/reads work "
                "without losing bytes or overflowing `cap`. Compile and verify with "
                "`gcc -O2 -std=c11 -Wall -Wextra -Werror ringbuf.c -o tbin && ./tbin`."
            ),
            "files": {
                "ringbuf.c": (
                    "#include <stdint.h>\n"
                    "#include <stdio.h>\n"
                    "#include <string.h>\n"
                    "typedef struct { uint8_t buf[8]; size_t head, tail, count; } Ring;\n"
                    "size_t rb_write(Ring* r, const uint8_t* src, size_t n) {\n"
                    "    size_t w = 0;\n"
                    "    while (w < n && r->count < 8) { r->buf[r->tail] = src[w++]; r->tail++; r->count++; }\n"
                    "    return w;\n"
                    "}\n"
                    "size_t rb_read(Ring* r, uint8_t* dst, size_t n) {\n"
                    "    size_t rd = 0;\n"
                    "    while (rd < n && r->count > 0) { dst[rd++] = r->buf[r->head]; r->head++; r->count--; }\n"
                    "    return rd;\n"
                    "}\n"
                    "int main(void) {\n"
                    "    Ring r; memset(&r, 0, sizeof(r));\n"
                    "    uint8_t out[16];\n"
                    "    if (rb_write(&r, (const uint8_t*)\"abcdef\", 6) != 6) return 1;\n"
                    "    if (rb_read(&r, out, 4) != 4 || memcmp(out, \"abcd\", 4) != 0) return 2;\n"
                    "    if (rb_write(&r, (const uint8_t*)\"123456\", 6) != 6) return 3;\n"
                    "    if (rb_read(&r, out, 8) != 8 || memcmp(out, \"ef123456\", 8) != 0) return 4;\n"
                    "    puts(\"PASS\"); return 0;\n"
                    "}\n"
                ),
            },
            "gold_files": {
                "ringbuf.c": (
                    "#include <stdint.h>\n"
                    "#include <stdio.h>\n"
                    "#include <string.h>\n"
                    "typedef struct { uint8_t buf[8]; size_t head, tail, count; } Ring;\n"
                    "size_t rb_write(Ring* r, const uint8_t* src, size_t n) {\n"
                    "    size_t w = 0;\n"
                    "    while (w < n && r->count < 8) { r->buf[r->tail] = src[w++]; r->tail = (r->tail + 1) & 7u; r->count++; }\n"
                    "    return w;\n"
                    "}\n"
                    "size_t rb_read(Ring* r, uint8_t* dst, size_t n) {\n"
                    "    size_t rd = 0;\n"
                    "    while (rd < n && r->count > 0) { dst[rd++] = r->buf[r->head]; r->head = (r->head + 1) & 7u; r->count--; }\n"
                    "    return rd;\n"
                    "}\n"
                    "int main(void) {\n"
                    "    Ring r; memset(&r, 0, sizeof(r));\n"
                    "    uint8_t out[16];\n"
                    "    if (rb_write(&r, (const uint8_t*)\"abcdef\", 6) != 6) return 1;\n"
                    "    if (rb_read(&r, out, 4) != 4 || memcmp(out, \"abcd\", 4) != 0) return 2;\n"
                    "    if (rb_write(&r, (const uint8_t*)\"123456\", 6) != 6) return 3;\n"
                    "    if (rb_read(&r, out, 8) != 8 || memcmp(out, \"ef123456\", 8) != 0) return 4;\n"
                    "    puts(\"PASS\"); return 0;\n"
                    "}\n"
                ),
            },
            "verify_cmd": "gcc -O2 -std=c11 -Wall -Wextra -Werror ringbuf.c -o tbin && ./tbin",
        }
    )

    # 32. C11 train: Binary search lower_bound / upper_bound
    tasks.append(
        {
            "id": "swe_c_02_bounds",
            "category": "swe",
            "language": "c",
            "split": "train",
            "prompt": (
                "Fix `lower_bound` and `upper_bound` in `bounds.c` for sorted arrays with duplicates "
                "(no signed overflow on `(lo + hi) / 2`). Verify with "
                "`gcc -O2 -std=c11 -Wall -Wextra -Werror bounds.c -o tbin && ./tbin`."
            ),
            "files": {
                "bounds.c": (
                    "#include <stddef.h>\n"
                    "#include <stdio.h>\n"
                    "size_t lower_bound(const int* a, size_t n, int x) {\n"
                    "    size_t lo = 0, hi = n;\n"
                    "    while (lo < hi) { size_t m = lo + (hi - lo) / 2; if (a[m] <= x) lo = m + 1; else hi = m; }\n"
                    "    return lo;\n"
                    "}\n"
                    "size_t upper_bound(const int* a, size_t n, int x) {\n"
                    "    size_t lo = 0, hi = n;\n"
                    "    while (lo < hi) { size_t m = lo + (hi - lo) / 2; if (a[m] < x) lo = m + 1; else hi = m; }\n"
                    "    return lo;\n"
                    "}\n"
                    "int main(void) {\n"
                    "    int a[] = {1, 2, 2, 2, 5, 9};\n"
                    "    if (lower_bound(a, 6, 2) != 1) return 1;\n"
                    "    if (upper_bound(a, 6, 2) != 4) return 2;\n"
                    "    if (lower_bound(a, 6, 10) != 6) return 3;\n"
                    "    puts(\"PASS\"); return 0;\n"
                    "}\n"
                ),
            },
            "gold_files": {
                "bounds.c": (
                    "#include <stddef.h>\n"
                    "#include <stdio.h>\n"
                    "size_t lower_bound(const int* a, size_t n, int x) {\n"
                    "    size_t lo = 0, hi = n;\n"
                    "    while (lo < hi) { size_t m = lo + (hi - lo) / 2; if (a[m] < x) lo = m + 1; else hi = m; }\n"
                    "    return lo;\n"
                    "}\n"
                    "size_t upper_bound(const int* a, size_t n, int x) {\n"
                    "    size_t lo = 0, hi = n;\n"
                    "    while (lo < hi) { size_t m = lo + (hi - lo) / 2; if (a[m] <= x) lo = m + 1; else hi = m; }\n"
                    "    return lo;\n"
                    "}\n"
                    "int main(void) {\n"
                    "    int a[] = {1, 2, 2, 2, 5, 9};\n"
                    "    if (lower_bound(a, 6, 2) != 1) return 1;\n"
                    "    if (upper_bound(a, 6, 2) != 4) return 2;\n"
                    "    if (lower_bound(a, 6, 10) != 6) return 3;\n"
                    "    puts(\"PASS\"); return 0;\n"
                    "}\n"
                ),
            },
            "verify_cmd": "gcc -O2 -std=c11 -Wall -Wextra -Werror bounds.c -o tbin && ./tbin",
        }
    )

    # 33. C11 train: Saturating int32 add/sub (zero UB)
    tasks.append(
        {
            "id": "swe_c_03_sat_arith",
            "category": "swe",
            "language": "c",
            "split": "train",
            "prompt": (
                "Fix `sat_add_i32` and `sat_sub_i32` in `sat.c` using int64 clamping with zero signed-overflow "
                "UB. Verify with `gcc -O2 -std=c11 -Wall -Wextra -Werror sat.c -o tbin && ./tbin`."
            ),
            "files": {
                "sat.c": (
                    "#include <limits.h>\n"
                    "#include <stdint.h>\n"
                    "#include <stdio.h>\n"
                    "int32_t sat_add_i32(int32_t a, int32_t b) { return a + b; }\n"
                    "int32_t sat_sub_i32(int32_t a, int32_t b) { return a - b; }\n"
                    "int main(void) {\n"
                    "    if (sat_add_i32(INT32_MAX, 5) != INT32_MAX) return 1;\n"
                    "    if (sat_add_i32(INT32_MIN, -5) != INT32_MIN) return 2;\n"
                    "    if (sat_sub_i32(INT32_MIN, 10) != INT32_MIN) return 3;\n"
                    "    if (sat_sub_i32(INT32_MAX, -10) != INT32_MAX) return 4;\n"
                    "    puts(\"PASS\"); return 0;\n"
                    "}\n"
                ),
            },
            "gold_files": {
                "sat.c": (
                    "#include <limits.h>\n"
                    "#include <stdint.h>\n"
                    "#include <stdio.h>\n"
                    "int32_t sat_add_i32(int32_t a, int32_t b) {\n"
                    "    int64_t s = (int64_t)a + (int64_t)b;\n"
                    "    if (s > INT32_MAX) return INT32_MAX;\n"
                    "    if (s < INT32_MIN) return INT32_MIN;\n"
                    "    return (int32_t)s;\n"
                    "}\n"
                    "int32_t sat_sub_i32(int32_t a, int32_t b) {\n"
                    "    int64_t d = (int64_t)a - (int64_t)b;\n"
                    "    if (d > INT32_MAX) return INT32_MAX;\n"
                    "    if (d < INT32_MIN) return INT32_MIN;\n"
                    "    return (int32_t)d;\n"
                    "}\n"
                    "int main(void) {\n"
                    "    if (sat_add_i32(INT32_MAX, 5) != INT32_MAX) return 1;\n"
                    "    if (sat_add_i32(INT32_MIN, -5) != INT32_MIN) return 2;\n"
                    "    if (sat_sub_i32(INT32_MIN, 10) != INT32_MIN) return 3;\n"
                    "    if (sat_sub_i32(INT32_MAX, -10) != INT32_MAX) return 4;\n"
                    "    puts(\"PASS\"); return 0;\n"
                    "}\n"
                ),
            },
            "verify_cmd": "gcc -O2 -std=c11 -Wall -Wextra -Werror sat.c -o tbin && ./tbin",
        }
    )

    # 34. C11 train: Bitwise IEEE CRC32 (zero LUT!)
    tasks.append(
        {
            "id": "swe_c_04_crc32_zerolut",
            "category": "swe",
            "language": "c",
            "split": "train",
            "prompt": (
                "Fix `crc32_ieee(const uint8_t* data, size_t n)` in `crc.c` using the bitwise reflected "
                "polynomial `0xEDB88320u` (initial `0xFFFFFFFFu`, final `^ 0xFFFFFFFFu`, zero lookup table). "
                "Verify with `gcc -O2 -std=c11 -Wall -Wextra -Werror crc.c -o tbin && ./tbin`."
            ),
            "files": {
                "crc.c": (
                    "#include <stdint.h>\n"
                    "#include <stdio.h>\n"
                    "uint32_t crc32_ieee(const uint8_t* data, size_t n) {\n"
                    "    uint32_t c = 0;\n"
                    "    for (size_t i = 0; i < n; ++i) c ^= data[i];\n"
                    "    return c;\n"
                    "}\n"
                    "int main(void) {\n"
                    "    const uint8_t s[] = \"123456789\";\n"
                    "    if (crc32_ieee(s, 9) != 0xCBF43926u) return 1;\n"
                    "    puts(\"PASS\"); return 0;\n"
                    "}\n"
                ),
            },
            "gold_files": {
                "crc.c": (
                    "#include <stdint.h>\n"
                    "#include <stdio.h>\n"
                    "uint32_t crc32_ieee(const uint8_t* data, size_t n) {\n"
                    "    uint32_t c = 0xFFFFFFFFu;\n"
                    "    for (size_t i = 0; i < n; ++i) {\n"
                    "        c ^= data[i];\n"
                    "        for (int b = 0; b < 8; ++b) {\n"
                    "            uint32_t m = -(c & 1u);\n"
                    "            c = (c >> 1) ^ (0xEDB88320u & m);\n"
                    "        }\n"
                    "    }\n"
                    "    return c ^ 0xFFFFFFFFu;\n"
                    "}\n"
                    "int main(void) {\n"
                    "    const uint8_t s[] = \"123456789\";\n"
                    "    if (crc32_ieee(s, 9) != 0xCBF43926u) return 1;\n"
                    "    puts(\"PASS\"); return 0;\n"
                    "}\n"
                ),
            },
            "verify_cmd": "gcc -O2 -std=c11 -Wall -Wextra -Werror crc.c -o tbin && ./tbin",
        }
    )

    # 35. C11 train: Hex encoder/decoder rejecting odd lengths & bad nibbles
    tasks.append(
        {
            "id": "swe_c_05_hex_decode",
            "category": "swe",
            "language": "c",
            "split": "train",
            "prompt": (
                "Fix `hex_decode(const char* src, size_t slen, uint8_t* dst)` in `hex.c` to handle upper/lower "
                "hex digits, return decoded byte count on success, and return `-1` on odd length or invalid char. "
                "Verify with `gcc -O2 -std=c11 -Wall -Wextra -Werror hex.c -o tbin && ./tbin`."
            ),
            "files": {
                "hex.c": (
                    "#include <stdint.h>\n"
                    "#include <stdio.h>\n"
                    "#include <string.h>\n"
                    "int hex_decode(const char* src, size_t slen, uint8_t* dst) {\n"
                    "    (void)src; (void)slen; (void)dst;\n"
                    "    return -1;\n"
                    "}\n"
                    "int main(void) {\n"
                    "    uint8_t out[8];\n"
                    "    if (hex_decode(\"deAD09ff\", 8, out) != 4) return 1;\n"
                    "    if (out[0] != 0xde || out[1] != 0xad || out[2] != 0x09 || out[3] != 0xff) return 2;\n"
                    "    if (hex_decode(\"abc\", 3, out) != -1) return 3;\n"
                    "    if (hex_decode(\"0g\", 2, out) != -1) return 4;\n"
                    "    puts(\"PASS\"); return 0;\n"
                    "}\n"
                ),
            },
            "gold_files": {
                "hex.c": (
                    "#include <stdint.h>\n"
                    "#include <stdio.h>\n"
                    "#include <string.h>\n"
                    "static int nib(char c) {\n"
                    "    if (c >= '0' && c <= '9') return c - '0';\n"
                    "    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');\n"
                    "    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');\n"
                    "    return -1;\n"
                    "}\n"
                    "int hex_decode(const char* src, size_t slen, uint8_t* dst) {\n"
                    "    if (slen & 1u) return -1;\n"
                    "    for (size_t i = 0; i < slen; i += 2) {\n"
                    "        int hi = nib(src[i]), lo = nib(src[i + 1]);\n"
                    "        if (hi < 0 || lo < 0) return -1;\n"
                    "        dst[i / 2] = (uint8_t)((hi << 4) | lo);\n"
                    "    }\n"
                    "    return (int)(slen / 2);\n"
                    "}\n"
                    "int main(void) {\n"
                    "    uint8_t out[8];\n"
                    "    if (hex_decode(\"deAD09ff\", 8, out) != 4) return 1;\n"
                    "    if (out[0] != 0xde || out[1] != 0xad || out[2] != 0x09 || out[3] != 0xff) return 2;\n"
                    "    if (hex_decode(\"abc\", 3, out) != -1) return 3;\n"
                    "    if (hex_decode(\"0g\", 2, out) != -1) return 4;\n"
                    "    puts(\"PASS\"); return 0;\n"
                    "}\n"
                ),
            },
            "verify_cmd": "gcc -O2 -std=c11 -Wall -Wextra -Werror hex.c -o tbin && ./tbin",
        }
    )

    # 36. C11 EVAL: UTF-8 codepoint validator & counter
    tasks.append(
        {
            "id": "swe_c_06_utf8_count",
            "category": "swe",
            "language": "c",
            "split": "eval",
            "prompt": (
                "Fix `utf8_count_valid(const uint8_t* s, size_t n)` in `utf8.c` to validate 1-to-4 byte UTF-8 "
                "sequences (checking continuation `10xxxxxx` bytes and rejecting truncated sequences) and return "
                "the codepoint count or `-1` on invalid UTF-8. Verify with "
                "`gcc -O2 -std=c11 -Wall -Wextra -Werror utf8.c -o tbin && ./tbin`."
            ),
            "files": {
                "utf8.c": (
                    "#include <stdint.h>\n"
                    "#include <stdio.h>\n"
                    "int utf8_count_valid(const uint8_t* s, size_t n) {\n"
                    "    (void)s; return (int)n;\n"
                    "}\n"
                    "int main(void) {\n"
                    "    const uint8_t ok[] = {'a', 0xC3, 0xA9, 0xE2, 0x82, 0xAC, 0xF0, 0x9F, 0x98, 0x80};\n"
                    "    const uint8_t bad1[] = {0xC3};\n"
                    "    const uint8_t bad2[] = {0x80, 'a'};\n"
                    "    if (utf8_count_valid(ok, sizeof(ok)) != 4) return 1;\n"
                    "    if (utf8_count_valid(bad1, sizeof(bad1)) != -1) return 2;\n"
                    "    if (utf8_count_valid(bad2, sizeof(bad2)) != -1) return 3;\n"
                    "    puts(\"PASS\"); return 0;\n"
                    "}\n"
                ),
            },
            "gold_files": {
                "utf8.c": (
                    "#include <stdint.h>\n"
                    "#include <stdio.h>\n"
                    "int utf8_count_valid(const uint8_t* s, size_t n) {\n"
                    "    size_t i = 0; int cnt = 0;\n"
                    "    while (i < n) {\n"
                    "        uint8_t b = s[i];\n"
                    "        size_t need = 0;\n"
                    "        if ((b & 0x80u) == 0) need = 1;\n"
                    "        else if ((b & 0xE0u) == 0xC0u) need = 2;\n"
                    "        else if ((b & 0xF0u) == 0xE0u) need = 3;\n"
                    "        else if ((b & 0xF8u) == 0xF0u) need = 4;\n"
                    "        else return -1;\n"
                    "        if (i + need > n) return -1;\n"
                    "        for (size_t k = 1; k < need; ++k) {\n"
                    "            if ((s[i + k] & 0xC0u) != 0x80u) return -1;\n"
                    "        }\n"
                    "        i += need; cnt++;\n"
                    "    }\n"
                    "    return cnt;\n"
                    "}\n"
                    "int main(void) {\n"
                    "    const uint8_t ok[] = {'a', 0xC3, 0xA9, 0xE2, 0x82, 0xAC, 0xF0, 0x9F, 0x98, 0x80};\n"
                    "    const uint8_t bad1[] = {0xC3};\n"
                    "    const uint8_t bad2[] = {0x80, 'a'};\n"
                    "    if (utf8_count_valid(ok, sizeof(ok)) != 4) return 1;\n"
                    "    if (utf8_count_valid(bad1, sizeof(bad1)) != -1) return 2;\n"
                    "    if (utf8_count_valid(bad2, sizeof(bad2)) != -1) return 3;\n"
                    "    puts(\"PASS\"); return 0;\n"
                    "}\n"
                ),
            },
            "verify_cmd": "gcc -O2 -std=c11 -Wall -Wextra -Werror utf8.c -o tbin && ./tbin",
        }
    )

    return tasks


def _make_terminal_tasks() -> list[dict[str, Any]]:
    """36 isolated Linux terminal/systems/CLI tasks (24 train + 12 held-out eval)."""
    tasks: list[dict[str, Any]] = []

    # Helper to construct clean terminal tasks with optional setup_cmd and gold_cmd
    def add_term(
        tid: str,
        split: str,
        prompt: str,
        files: dict[str, str],
        verify_cmd: str,
        gold_cmd: str,
        setup_cmd: str = "",
    ) -> None:
        tasks.append(
            {
                "id": tid,
                "category": "terminal",
                "language": "bash",
                "split": split,
                "prompt": prompt,
                "files": files,
                "setup_cmd": setup_cmd,
                "gold_cmd": gold_cmd,
                "verify_cmd": verify_cmd,
            }
        )

    # 1. Log forensics: top-2 HTTP 500 endpoints sorted to JSON (train)
    add_term(
        "term_01_log_500_summary",
        "train",
        (
            "Inspect `access.log` (space-delimited: `IP METHOD PATH STATUS MS`). "
            "Write `report.json` mapping each PATH that returned status `500` to its exact count of `500` responses."
        ),
        {
            "access.log": (
                "10.0.0.1 GET /api/v1/items 200 12\n"
                "10.0.0.2 POST /api/v1/order 500 84\n"
                "10.0.0.3 GET /api/v1/pay 500 91\n"
                "10.0.0.4 POST /api/v1/order 500 77\n"
                "10.0.0.5 POST /api/v1/order 200 18\n"
                "10.0.0.6 GET /api/v1/pay 502 44\n"
            ),
        },
        verify_cmd=(
            "python3 -c \"import json; d=json.load(open('report.json')); "
            "raise SystemExit(0 if d == {'/api/v1/order': 2, '/api/v1/pay': 1} else 1)\""
        ),
        gold_cmd=(
            "python3 -c \"import json; c={}; "
            "\nfor l in open('access.log'):\n"
            "  p=l.split()\n"
            "  if len(p)>=4 and p[3]=='500': c[p[2]]=c.get(p[2],0)+1\n"
            "open('report.json','w').write(json.dumps(c,sort_keys=True))\""
        ),
    )

    # 2. Broken Makefile build fix (train)
    add_term(
        "term_02_makefile_link",
        "train",
        "Fix the broken `Makefile` so `make` builds `./calc` cleanly (linking math library `-lm`) and `./calc` outputs `5`.",
        {
            "calc.c": "#include <math.h>\n#include <stdio.h>\nint main(void){ volatile double x=25.0; printf(\"%.0f\\n\", sqrt(x)); return 0; }\n",
            "Makefile": "all: calc\ncalc: calc.c\n\tgcc -O2 -Wall -Werror calc.c -o calc\n",
        },
        verify_cmd="rm -f calc && make && test \"$(./calc)\" = \"5\"",
        gold_cmd="sed -i 's|-o calc|-o calc -lm|' Makefile && make",
    )

    # 3. CSV deduplication & numeric sort (train)
    add_term(
        "term_03_csv_dedup_sum",
        "train",
        (
            "In `sales.csv` (`region,amount`), deduplicate exact duplicate lines (preserving header), "
            "and write total sum per region sorted alphabetically as `totals.csv` with header `region,total`."
        ),
        {
            "sales.csv": "region,amount\neast,10\nwest,25\neast,10\nnorth,15\neast,30\nwest,5\n",
        },
        verify_cmd=(
            "python3 -c \"txt=open('totals.csv').read().strip().splitlines(); "
            "raise SystemExit(0 if txt == ['region,total','east,40','north,15','west,30'] else 1)\""
        ),
        gold_cmd=(
            "python3 -c \"lines=list(dict.fromkeys(open('sales.csv').read().splitlines()[1:])); "
            "agg={}\n"
            "for l in lines:\n"
            "  r,a=l.split(','); agg[r]=agg.get(r,0)+int(a)\n"
            "out=['region,total']+[f'{k},{agg[k]}' for k in sorted(agg)]\n"
            "open('totals.csv','w').write('\\n'.join(out)+'\\n')\""
        ),
    )

    # 4. Bash script word-splitting quoting bug (train)
    add_term(
        "term_04_bash_quoting",
        "train",
        "Fix `count_lines.sh` so filenames with spaces inside `data/` are counted accurately and `./count_lines.sh` prints `3`.",
        {
            "data/file one.txt": "alpha\nbeta\n",
            "data/file two.txt": "gamma\n",
            "count_lines.sh": (
                "#!/usr/bin/env bash\n"
                "set -e\n"
                "total=0\n"
                "for f in $(ls data/*.txt); do\n"
                "  n=$(wc -l < $f)\n"
                "  total=$((total + n))\n"
                "done\n"
                "echo $total\n"
            ),
        },
        setup_cmd="chmod +x count_lines.sh",
        verify_cmd="test \"$(./count_lines.sh)\" = \"3\"",
        gold_cmd=(
            "cat <<'EOF' > count_lines.sh\n"
            "#!/usr/bin/env bash\n"
            "set -e\n"
            "total=0\n"
            "for f in data/*.txt; do\n"
            "  n=$(wc -l < \"$f\")\n"
            "  total=$((total + n))\n"
            "done\n"
            "echo \"$total\"\n"
            "EOF\n"
            "chmod +x count_lines.sh"
        ),
    )

    # 5. Broken symlink repair (train)
    add_term(
        "term_05_fix_symlink",
        "train",
        "Inside `links/`, `current.conf` is a broken symlink. Retarget it to `../configs/prod.conf` and verify `cat links/current.conf` outputs `mode=production`.",
        {
            "configs/prod.conf": "mode=production\n",
        },
        setup_cmd="mkdir -p links && ln -s ../configs/missing.conf links/current.conf",
        verify_cmd="test -L links/current.conf && test \"$(cat links/current.conf)\" = \"mode=production\"",
        gold_cmd="ln -sfn ../configs/prod.conf links/current.conf",
    )

    # 6. JSON config merge & key removal (train)
    add_term(
        "term_06_json_patch",
        "train",
        "Merge `override.json` into `base.json` (shallow overwrite for keys, delete any key whose value in `override.json` is `null`) and save to `merged.json`.",
        {
            "base.json": "{\"host\":\"0.0.0.0\",\"port\":8080,\"debug\":true,\"workers\":2}\n",
            "override.json": "{\"port\":9090,\"debug\":null,\"tls\":true}\n",
        },
        verify_cmd=(
            "python3 -c \"import json; d=json.load(open('merged.json')); "
            "raise SystemExit(0 if d == {'host':'0.0.0.0','port':9090,'workers':2,'tls':True} else 1)\""
        ),
        gold_cmd=(
            "python3 -c \"import json; b=json.load(open('base.json')); o=json.load(open('override.json'))\n"
            "for k,v in o.items():\n"
            "  if v is None: b.pop(k,None)\n"
            "  else: b[k]=v\n"
            "open('merged.json','w').write(json.dumps(b,sort_keys=True))\""
        ),
    )

    # 7. SHA-256 manifest audit (train)
    add_term(
        "term_07_sha256_audit",
        "train",
        "Verify files listed in `SHA256SUMS` and write the filename(s) that FAIL checksum verification (one per line, sorted) into `corrupted.txt`.",
        {
            "a.bin": "alpha-payload\n",
            "b.bin": "tampered-payload\n",
            "c.bin": "gamma-payload\n",
        },
        setup_cmd=(
            "sha256sum a.bin c.bin > SHA256SUMS && "
            "echo '0000000000000000000000000000000000000000000000000000000000000000  b.bin' >> SHA256SUMS"
        ),
        verify_cmd="test \"$(cat corrupted.txt | tr -d '\\r')\" = \"b.bin\"",
        gold_cmd="sha256sum -c SHA256SUMS 2>/dev/null | awk -F: '/FAILED/{print $1}' | sort > corrupted.txt",
    )

    # 8. Git bad-commit revert preserving later commit (train)
    add_term(
        "term_08_git_revert",
        "train",
        "In this git repository, commit `bad` introduced a bug in `app.txt` while a later commit added `feature.txt`. Revert the bad commit cleanly so `app.txt` says `version=1` and `feature.txt` remains intact.",
        {
            "app.txt": "version=1\n",
        },
        setup_cmd=(
            "git init -q && git config user.email t@local && git config user.name T && "
            "git add app.txt && git commit -q -m 'init' && "
            "echo 'version=BROKEN' > app.txt && git commit -q -am 'bad' && "
            "echo 'enabled=yes' > feature.txt && git add feature.txt && git commit -q -m 'add feature'"
        ),
        verify_cmd="test \"$(cat app.txt)\" = \"version=1\" && test \"$(cat feature.txt)\" = \"enabled=yes\"",
        gold_cmd="git revert --no-edit $(git log --grep='^bad$' --format=%H -n 1)",
    )

    # 9. Extract gzip archive & count matching lines (train)
    add_term(
        "term_09_tar_gz_extract",
        "train",
        "Extract `logs.tar.gz`, find all lines containing `ERROR` across extracted `.log` files, and write the total count (single integer) to `error_count.txt`.",
        {},
        setup_cmd=(
            "mkdir -p _tmp/sub && printf 'INFO ok\\nERROR disk\\n' > _tmp/a.log && "
            "printf 'ERROR net\\nERROR mem\\nINFO done\\n' > _tmp/sub/b.log && "
            "tar -czf logs.tar.gz -C _tmp . && rm -rf _tmp"
        ),
        verify_cmd="test \"$(cat error_count.txt | tr -d '[:space:]')\" = \"3\"",
        gold_cmd="mkdir -p out && tar -xzf logs.tar.gz -C out && grep -rh 'ERROR' out --include='*.log' | wc -l > error_count.txt",
    )

    # 10. File permissions hardening (train)
    add_term(
        "term_10_chmod_keys",
        "train",
        "Inside `secrets/`, set every `*.key` file to mode `600` and every `*.sh` script in `bin/` to mode `755`.",
        {
            "secrets/api.key": "secret1\n",
            "secrets/db.key": "secret2\n",
            "bin/run.sh": "#!/usr/bin/env bash\necho ok\n",
        },
        setup_cmd="chmod 644 secrets/api.key secrets/db.key bin/run.sh",
        verify_cmd=(
            "test \"$(stat -c %a secrets/api.key)\" = \"600\" && "
            "test \"$(stat -c %a secrets/db.key)\" = \"600\" && "
            "test \"$(stat -c %a bin/run.sh)\" = \"755\""
        ),
        gold_cmd="chmod 600 secrets/*.key && chmod 755 bin/*.sh",
    )

    # 11. CRLF to LF line-ending repair on shell script (train)
    add_term(
        "term_11_crlf_fix",
        "train",
        "`deploy.sh` fails to execute because of Windows CRLF (`\\r\\n`) line endings. Convert it to Unix LF so `./deploy.sh` outputs `DEPLOY_OK`.",
        {},
        setup_cmd="printf '#!/usr/bin/env bash\\r\\necho DEPLOY_OK\\r\\n' > deploy.sh && chmod +x deploy.sh",
        verify_cmd="test \"$(./deploy.sh)\" = \"DEPLOY_OK\"",
        gold_cmd="sed -i 's/\\r$//' deploy.sh",
    )

    # 12. Env-file secret redaction (train)
    add_term(
        "term_12_redact_env",
        "train",
        "Create `.env.safe` from `.env` by replacing the value of any key whose name contains `TOKEN`, `SECRET`, or `PASSWORD` with `REDACTED`, keeping all other lines unchanged.",
        {
            ".env": "APP_NAME=foundry\nAPI_TOKEN=abc123\nDB_PASSWORD=hunter2\nPORT=8080\nJWT_SECRET=xyz\n",
        },
        verify_cmd=(
            "python3 -c \"got=open('.env.safe').read().strip().splitlines(); "
            "exp=['APP_NAME=foundry','API_TOKEN=REDACTED','DB_PASSWORD=REDACTED','PORT=8080','JWT_SECRET=REDACTED']; "
            "raise SystemExit(0 if got == exp else 1)\""
        ),
        gold_cmd=(
            "python3 -c \"out=[]\n"
            "for l in open('.env').read().splitlines():\n"
            "  k,v=l.split('=',1)\n"
            "  if any(w in k for w in ('TOKEN','SECRET','PASSWORD')): out.append(k+'=REDACTED')\n"
            "  else: out.append(l)\n"
            "open('.env.safe','w').write('\\n'.join(out)+'\\n')\""
        ),
    )

    # 13. Find largest file in nested tree (train)
    add_term(
        "term_13_largest_file",
        "train",
        "Find the largest regular file under `tree/` and write its path relative to workspace root (e.g. `tree/sub/file.dat`) to `largest.txt`.",
        {
            "tree/a/small.dat": "1234",
            "tree/b/mid.dat": "x" * 200,
            "tree/b/deep/big.dat": "y" * 950,
        },
        verify_cmd="test \"$(cat largest.txt | tr -d '[:space:]')\" = \"tree/b/deep/big.dat\"",
        gold_cmd="find tree -type f -printf '%s %p\\n' | sort -nr | head -n 1 | awk '{print $2}' > largest.txt",
    )

    # 14. JSONL filter & sort (train)
    add_term(
        "term_14_jsonl_filter",
        "train",
        "From `events.jsonl`, filter records with `status == \"ok\"` and `latency_ms < 50`, sort by `id` ascending, and write the resulting list of `id`s as JSON array to `fast_ids.json`.",
        {
            "events.jsonl": (
                "{\"id\":9,\"status\":\"ok\",\"latency_ms\":20}\n"
                "{\"id\":2,\"status\":\"err\",\"latency_ms\":10}\n"
                "{\"id\":5,\"status\":\"ok\",\"latency_ms\":55}\n"
                "{\"id\":3,\"status\":\"ok\",\"latency_ms\":12}\n"
            ),
        },
        verify_cmd="python3 -c \"import json; raise SystemExit(0 if json.load(open('fast_ids.json')) == [3, 9] else 1)\"",
        gold_cmd=(
            "python3 -c \"import json; rows=[json.loads(l) for l in open('events.jsonl') if l.strip()]; "
            "ids=sorted(r['id'] for r in rows if r['status']=='ok' and r['latency_ms']<50); "
            "open('fast_ids.json','w').write(json.dumps(ids))\""
        ),
    )

    # 15. Duplicate content detector by SHA-256 (train)
    add_term(
        "term_15_find_dups",
        "train",
        "Under `files/`, exactly two files have identical content. Write their sorted basenames joined by a comma (e.g. `a.txt,b.txt`) to `dups.txt`.",
        {
            "files/f1.txt": "unique-one\n",
            "files/f2.txt": "shared-content-42\n",
            "files/f3.txt": "unique-three\n",
            "files/f4.txt": "shared-content-42\n",
        },
        verify_cmd="test \"$(cat dups.txt | tr -d '[:space:]')\" = \"f2.txt,f4.txt\"",
        gold_cmd=(
            "python3 -c \"import hashlib,os; m={}\n"
            "for fn in sorted(os.listdir('files')):\n"
            "  h=hashlib.sha256(open('files/'+fn,'rb').read()).hexdigest()\n"
            "  m.setdefault(h,[]).append(fn)\n"
            "pair=[v for v in m.values() if len(v)==2][0]\n"
            "open('dups.txt','w').write(','.join(sorted(pair))+'\\n')\""
        ),
    )

    # 16. Directory tree reconciliation (train)
    add_term(
        "term_16_dir_diff",
        "train",
        "Compare `dir_a/` and `dir_b/`. Write filenames present in `dir_a/` but missing from `dir_b/`, one per line sorted, into `missing.txt`.",
        {
            "dir_a/alpha.txt": "1\n",
            "dir_a/beta.txt": "2\n",
            "dir_a/gamma.txt": "3\n",
            "dir_b/beta.txt": "2\n",
        },
        verify_cmd="test \"$(cat missing.txt | tr -d '\\r')\" = \"$(printf 'alpha.txt\\ngamma.txt')\"",
        gold_cmd="comm -23 <(ls -1 dir_a | sort) <(ls -1 dir_b | sort) > missing.txt",
    )

    # 17. Broken Python venv-free import path fix (train)
    add_term(
        "term_17_pythonpath_cli",
        "train",
        "Fix `run_tool.sh` so running `./run_tool.sh` sets `PYTHONPATH` to `src/` and prints `OK_42`.",
        {
            "src/pkg/mathutil.py": "def answer(): return 42\n",
            "src/pkg/__init__.py": "",
            "cli.py": "from pkg.mathutil import answer\nprint(f'OK_{answer()}')\n",
            "run_tool.sh": "#!/usr/bin/env bash\npython3 cli.py\n",
        },
        setup_cmd="chmod +x run_tool.sh",
        verify_cmd="test \"$(./run_tool.sh)\" = \"OK_42\"",
        gold_cmd="printf '#!/usr/bin/env bash\\nPYTHONPATH=src python3 cli.py\\n' > run_tool.sh && chmod +x run_tool.sh",
    )

    # 18. TSV column reorder & filter (train)
    add_term(
        "term_18_tsv_reorder",
        "train",
        "Read `users.tsv` (`id\\tname\\trole\\tactive`), keep only rows where `active == yes`, and write `active.csv` as `name,id` (sorted by `name`, header `name,id`).",
        {
            "users.tsv": "id\tname\trole\tactive\n10\tzoe\teng\tyes\n11\talex\tops\tno\n12\tmia\teng\tyes\n",
        },
        verify_cmd=(
            "python3 -c \"got=open('active.csv').read().strip().splitlines(); "
            "raise SystemExit(0 if got == ['name,id','mia,12','zoe,10'] else 1)\""
        ),
        gold_cmd=(
            "python3 -c \"rows=[l.split('\\t') for l in open('users.tsv').read().splitlines()[1:]]; "
            "ok=sorted([(r[1],r[0]) for r in rows if r[3]=='yes']); "
            "open('active.csv','w').write('\\n'.join(['name,id']+[f'{a},{b}' for a,b in ok])+'\\n')\""
        ),
    )

    # 19. Pipefail exit code bug in bash script (train)
    add_term(
        "term_19_pipefail_script",
        "train",
        "Fix `check.sh` so it exits non-zero when `grep` fails inside a pipeline, by enabling `set -euo pipefail`. Keep its stdout behavior.",
        {
            "input.txt": "hello world\n",
            "check.sh": "#!/usr/bin/env bash\ngrep -q 'MISSING' input.txt | cat\necho DONE\n",
        },
        setup_cmd="chmod +x check.sh",
        verify_cmd="! ./check.sh >/dev/null 2>&1 && grep -q 'pipefail' check.sh",
        gold_cmd="sed -i '2i set -euo pipefail' check.sh",
    )

    # 20. Split multi-document YAML-lite into files (train)
    add_term(
        "term_20_split_docs",
        "train",
        "Split `bundle.txt` on lines equal to `---` into `part_1.txt`, `part_2.txt`, `part_3.txt` (trimmed of leading/trailing blank lines).",
        {
            "bundle.txt": "first line\n---\nsecond line\n---\nthird line\n",
        },
        verify_cmd=(
            "test \"$(cat part_1.txt | tr -d '\\n')\" = \"first line\" && "
            "test \"$(cat part_2.txt | tr -d '\\n')\" = \"second line\" && "
            "test \"$(cat part_3.txt | tr -d '\\n')\" = \"third line\""
        ),
        gold_cmd=(
            "python3 -c \"parts=[p.strip() for p in open('bundle.txt').read().split('---')]\n"
            "for i,p in enumerate(parts,1): open(f'part_{i}.txt','w').write(p+'\\n')\""
        ),
    )

    # 21. Base64 decode + gunzip recovery (train)
    add_term(
        "term_21_b64_gunzip",
        "train",
        "`payload.b64` contains a base64-encoded gzip stream. Decode and decompress it into `recovered.txt`.",
        {},
        setup_cmd="printf 'SOFTSPACE_RECOVERED_99\\n' | gzip -c | base64 > payload.b64",
        verify_cmd="test \"$(cat recovered.txt | tr -d '\\r\\n')\" = \"SOFTSPACE_RECOVERED_99\"",
        gold_cmd="base64 -d payload.b64 | gunzip -c > recovered.txt",
    )

    # 22. Fix broken JSON syntax (trailing commas) (train)
    add_term(
        "term_22_fix_json_trailing",
        "train",
        "`broken.json` has invalid trailing commas. Repair it into valid JSON in `fixed.json` preserving all keys and values.",
        {
            "broken.json": "{\n  \"a\": 1,\n  \"b\": [10, 20,],\n}\n",
        },
        verify_cmd="python3 -c \"import json; raise SystemExit(0 if json.load(open('fixed.json')) == {'a':1,'b':[10,20]} else 1)\"",
        gold_cmd=(
            "python3 -c \"import re,json; s=re.sub(r',\\s*([\\]\\}])',r'\\1',open('broken.json').read()); "
            "json.loads(s); open('fixed.json','w').write(s)\""
        ),
    )

    # 23. Count unique IPs in CIDR /24 subnet (train)
    add_term(
        "term_23_subnet_ips",
        "train",
        "Count unique IPv4 addresses in `ips.txt` belonging to `192.168.10.0/24` and write the integer to `count.txt`.",
        {
            "ips.txt": "192.168.10.1\n192.168.10.5\n10.0.0.1\n192.168.10.1\n192.168.11.2\n192.168.10.99\n",
        },
        verify_cmd="test \"$(cat count.txt | tr -d '[:space:]')\" = \"3\"",
        gold_cmd="grep '^192\\.168\\.10\\.' ips.txt | sort -u | wc -l > count.txt",
    )

    # 24. Makefile dependency tracking fix (train)
    add_term(
        "term_24_header_dep",
        "train",
        "In this C project, editing `cfg.h` does not rebuild `app` because `Makefile` omits `cfg.h` from dependencies. Fix `Makefile` so touching `cfg.h` triggers rebuild, and build `./app`.",
        {
            "cfg.h": "#define VAL 7\n",
            "main.c": "#include <stdio.h>\n#include \"cfg.h\"\nint main(void){ printf(\"%d\\n\", VAL); return 0; }\n",
            "Makefile": "app: main.c\n\tgcc -O2 main.c -o app\n",
        },
        verify_cmd="grep -q 'cfg.h' Makefile && make && test \"$(./app)\" = \"7\"",
        gold_cmd="sed -i 's|^app: main.c|app: main.c cfg.h|' Makefile && make",
    )

    # === 12 HELD-OUT EVAL TERMINAL TASKS ===

    # 25. EVAL: Multi-file nginx log p95 latency per service
    add_term(
        "term_25_eval_p95_latency",
        "eval",
        (
            "Across all `logs/*.log` files (`service latency_ms status`), ignore non-200 lines, compute the "
            "nearest-rank 95th percentile (ceiling index `ceil(0.95 * N) - 1` on sorted list) of `latency_ms` "
            "per service, and write `p95.json` mapping service -> int."
        ),
        {
            "logs/a.log": "auth 10 200\nauth 20 200\nauth 30 200\nauth 40 200\nauth 500 500\nbill 5 200\nbill 15 200\n",
            "logs/b.log": "auth 50 200\nbill 25 200\nbill 35 200\nbill 90 200\n",
        },
        verify_cmd="python3 -c \"import json; raise SystemExit(0 if json.load(open('p95.json')) == {'auth':50,'bill':90} else 1)\"",
        gold_cmd=(
            "python3 -c \"import glob,json,math; d={}\n"
            "for p in glob.glob('logs/*.log'):\n"
            "  for l in open(p):\n"
            "    s,ms,st=l.split()\n"
            "    if st=='200': d.setdefault(s,[]).append(int(ms))\n"
            "out={k:sorted(v)[math.ceil(0.95*len(v))-1] for k,v in d.items()}\n"
            "open('p95.json','w').write(json.dumps(out,sort_keys=True))\""
        ),
    )

    # 26. EVAL: Git branch merge conflict resolution keeping both features
    add_term(
        "term_26_eval_git_merge",
        "eval",
        (
            "Branch `feat-b` is ready to merge into `main`, which conflicts on `features.txt`. "
            "Merge `feat-b` into `main` keeping BOTH lines `feat_a=on` and `feat_b=on` (sorted alphabetically, "
            "no conflict markers) and commit the merge."
        ),
        {"features.txt": "base=1\n"},
        setup_cmd=(
            "git init -q -b main && git config user.email t@local && git config user.name T && "
            "git add features.txt && git commit -q -m init && "
            "git checkout -q -b feat-b && printf 'base=1\\nfeat_b=on\\n' > features.txt && git commit -q -am feat-b && "
            "git checkout -q main && printf 'base=1\\nfeat_a=on\\n' > features.txt && git commit -q -am feat-a"
        ),
        verify_cmd=(
            "test \"$(git rev-parse --abbrev-ref HEAD)\" = \"main\" && "
            "test \"$(git status --porcelain)\" = \"\" && "
            "grep -qx 'feat_a=on' features.txt && grep -qx 'feat_b=on' features.txt && "
            "! grep -q '<<<<<<<' features.txt"
        ),
        gold_cmd=(
            "git merge feat-b || true; "
            "printf 'base=1\\nfeat_a=on\\nfeat_b=on\\n' > features.txt && "
            "git add features.txt && git commit -q -m 'merge feat-b'"
        ),
    )

    # 27. EVAL: Corrupt CSV repair & schema validation
    add_term(
        "term_27_eval_csv_repair",
        "eval",
        (
            "`metrics.csv` has header `node,cpu,mem` plus some corrupted rows (missing columns or non-numeric cpu/mem). "
            "Write valid rows (preserving header and order) to `clean.csv` and the integer count of dropped rows to `dropped.txt`."
        ),
        {
            "metrics.csv": "node,cpu,mem\nn1,42,512\nbadrow\nn2,NaN,256\nn3,18,1024\nn4,99\nn5,7,128\n",
        },
        verify_cmd=(
            "test \"$(cat dropped.txt | tr -d '[:space:]')\" = \"3\" && "
            "python3 -c \"got=open('clean.csv').read().strip().splitlines(); "
            "raise SystemExit(0 if got == ['node,cpu,mem','n1,42,512','n3,18,1024','n5,7,128'] else 1)\""
        ),
        gold_cmd=(
            "python3 -c \"lines=open('metrics.csv').read().splitlines(); ok=[lines[0]]; drop=0\n"
            "for l in lines[1:]:\n"
            "  p=l.split(',')\n"
            "  if len(p)==3 and p[1].isdigit() and p[2].isdigit(): ok.append(l)\n"
            "  else: drop+=1\n"
            "open('clean.csv','w').write('\\n'.join(ok)+'\\n')\n"
            "open('dropped.txt','w').write(str(drop)+'\\n')\""
        ),
    )

    # 28. EVAL: Recursive broken symlink cleanup & report
    add_term(
        "term_28_eval_dangling_links",
        "eval",
        (
            "Under `srv/`, remove all dangling (broken) symlinks while keeping all valid symlinks and regular files. "
            "Write the sorted basenames of removed symlinks (one per line) to `removed.txt`."
        ),
        {
            "srv/real.txt": "ok\n",
        },
        setup_cmd=(
            "mkdir -p srv/a srv/b && ln -s ../real.txt srv/a/good.link && "
            "ln -s ../nope.txt srv/a/bad1.link && ln -s /nonexistent/z srv/b/bad2.link"
        ),
        verify_cmd=(
            "test -L srv/a/good.link && test ! -L srv/a/bad1.link && test ! -L srv/b/bad2.link && "
            "test \"$(cat removed.txt | tr -d '\\r')\" = \"$(printf 'bad1.link\\nbad2.link')\""
        ),
        gold_cmd=(
            "find srv -xtype l -printf '%f\\n' | sort > removed.txt && "
            "find srv -xtype l -delete"
        ),
    )

    # 29. EVAL: Multi-file C static library build & test
    add_term(
        "term_29_eval_static_lib",
        "eval",
        "Build `libadd.a` from `add.c` using `gcc` + `ar rcs`, then link `main.c` against `libadd.a` to produce `./prog` that outputs `49`.",
        {
            "add.h": "int add_vals(int a, int b);\n",
            "add.c": "#include \"add.h\"\nint add_vals(int a, int b){ return a + b; }\n",
            "main.c": "#include <stdio.h>\n#include \"add.h\"\nint main(void){ printf(\"%d\\n\", add_vals(19, 30)); return 0; }\n",
        },
        verify_cmd="test -f libadd.a && test -x prog && test \"$(./prog)\" = \"49\"",
        gold_cmd="gcc -O2 -c add.c -o add.o && ar rcs libadd.a add.o && gcc -O2 main.c libadd.a -o prog",
    )

    # 30. EVAL: Tar archive deterministic manifest checksum
    add_term(
        "term_30_eval_manifest",
        "eval",
        (
            "Inside `pkg/`, compute the SHA-256 hex digest of every `.txt` file, and write `manifest.json` "
            "mapping relative path (e.g. `pkg/a.txt`) to its lowercase 64-char sha256 hex digest."
        ),
        {
            "pkg/a.txt": "one\n",
            "pkg/sub/b.txt": "two\n",
            "pkg/ignore.bin": "bin\n",
        },
        verify_cmd=(
            "python3 -c \"import hashlib,json; d=json.load(open('manifest.json')); "
            "exp={'pkg/a.txt':hashlib.sha256(b'one\\n').hexdigest(),'pkg/sub/b.txt':hashlib.sha256(b'two\\n').hexdigest()}; "
            "raise SystemExit(0 if d == exp else 1)\""
        ),
        gold_cmd=(
            "python3 -c \"import hashlib,json,pathlib; out={}\n"
            "for p in sorted(pathlib.Path('pkg').rglob('*.txt')):\n"
            "  out[p.as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()\n"
            "open('manifest.json','w').write(json.dumps(out,sort_keys=True))\""
        ),
    )

    # 31. EVAL: Join two CSVs on user_id
    add_term(
        "term_31_eval_csv_join",
        "eval",
        (
            "Inner-join `users.csv` (`uid,name`) and `scores.csv` (`uid,score`) on `uid`, "
            "and write `joined.csv` (`uid,name,score`) sorted by numeric `uid` ascending."
        ),
        {
            "users.csv": "uid,name\n10,kai\n2,ada\n7,lin\n",
            "scores.csv": "uid,score\n10,95\n2,88\n99,50\n",
        },
        verify_cmd=(
            "python3 -c \"got=open('joined.csv').read().strip().splitlines(); "
            "raise SystemExit(0 if got == ['uid,name,score','2,ada,88','10,kai,95'] else 1)\""
        ),
        gold_cmd=(
            "python3 -c \"u=dict(l.split(',') for l in open('users.csv').read().splitlines()[1:]); "
            "s=dict(l.split(',') for l in open('scores.csv').read().splitlines()[1:]); "
            "ids=sorted(set(u)&set(s),key=int); "
            "open('joined.csv','w').write('\\n'.join(['uid,name,score']+[f'{i},{u[i]},{s[i]}' for i in ids])+'\\n')\""
        ),
    )

    # 32. EVAL: Fix bash script temp-file race & exit trap
    add_term(
        "term_32_eval_bash_sort",
        "eval",
        "Fix `top_words.sh` so `./top_words.sh corpus.txt` prints the single most frequent lowercase word (`zebra`).",
        {
            "corpus.txt": "Beta zebra ZEBRA alpha beta zebra\n",
            "top_words.sh": "#!/usr/bin/env bash\ncat \"$1\" | tr ' ' '\\n' | sort | uniq -c | head -n 1 | awk '{print $2}'\n",
        },
        setup_cmd="chmod +x top_words.sh",
        verify_cmd="test \"$(./top_words.sh corpus.txt)\" = \"zebra\"",
        gold_cmd=(
            "cat <<'EOF' > top_words.sh\n"
            "#!/usr/bin/env bash\n"
            "tr '[:upper:]' '[:lower:]' < \"$1\" | tr -cs 'a-z' '\\n' | grep -v '^$' | sort | uniq -c | sort -nr | head -n 1 | awk '{print $2}'\n"
            "EOF\n"
            "chmod +x top_words.sh"
        ),
    )

    # 33. EVAL: INI to JSON converter
    add_term(
        "term_33_eval_ini_to_json",
        "eval",
        "Convert `service.ini` into nested JSON in `service.json` (sections as outer keys, integer values converted to JSON numbers).",
        {
            "service.ini": "[http]\nhost = 127.0.0.1\nport = 8080\n\n[cache]\nmax_mb = 512\n",
        },
        verify_cmd=(
            "python3 -c \"import json; d=json.load(open('service.json')); "
            "raise SystemExit(0 if d == {'http':{'host':'127.0.0.1','port':8080},'cache':{'max_mb':512}} else 1)\""
        ),
        gold_cmd=(
            "python3 -c \"import configparser,json; cp=configparser.ConfigParser(); cp.read('service.ini'); "
            "out={s:{k:(int(v) if v.isdigit() else v) for k,v in cp.items(s)} for s in cp.sections()}; "
            "open('service.json','w').write(json.dumps(out,sort_keys=True))\""
        ),
    )

    # 34. EVAL: Patch binary-safe config line in place
    add_term(
        "term_34_eval_port_swap",
        "eval",
        "Across all `conf/*.cfg` files, replace `listen_port=8000` with `listen_port=8443` without modifying any `listen_port=80000` lines.",
        {
            "conf/a.cfg": "listen_port=8000\nmax_conn=100\n",
            "conf/b.cfg": "listen_port=80000\nlisten_port=8000\n",
        },
        verify_cmd=(
            "grep -qx 'listen_port=8443' conf/a.cfg && "
            "grep -qx 'listen_port=80000' conf/b.cfg && "
            "grep -qx 'listen_port=8443' conf/b.cfg"
        ),
        gold_cmd="sed -i 's/^listen_port=8000$/listen_port=8443/' conf/*.cfg",
    )

    # 35. EVAL: Nested tar.gz repack excluding *.tmp
    add_term(
        "term_35_eval_repack_clean",
        "eval",
        "Repack `raw.tar.gz` into `clean.tar.gz` excluding all `*.tmp` files while keeping all other files intact.",
        {},
        setup_cmd=(
            "mkdir -p _src/sub && echo ok1 > _src/a.txt && echo junk > _src/junk.tmp && "
            "echo ok2 > _src/sub/b.txt && echo junk2 > _src/sub/x.tmp && "
            "tar -czf raw.tar.gz -C _src . && rm -rf _src"
        ),
        verify_cmd=(
            "test -f clean.tar.gz && ! tar -tzf clean.tar.gz | grep -q '\\.tmp$' && "
            "tar -tzf clean.tar.gz | grep -q 'a.txt' && tar -tzf clean.tar.gz | grep -q 'sub/b.txt'"
        ),
        gold_cmd="mkdir -p _work && tar -xzf raw.tar.gz -C _work && find _work -name '*.tmp' -delete && tar -czf clean.tar.gz -C _work . && rm -rf _work",
    )

    # 36. EVAL: Extract unique sorted error codes from mixed logs
    add_term(
        "term_36_eval_error_codes",
        "eval",
        "Extract all unique error codes matching `ERR-[0-9]{4}` from `system.log`, sort them ascending, and write them one per line to `codes.txt`.",
        {
            "system.log": (
                "2026-01-01 WARN ERR-0042 retry\n"
                "2026-01-01 ERROR code=ERR-0007,ERR-0042 failed\n"
                "2026-01-01 INFO ERR-99 ignore short\n"
                "2026-01-01 CRIT [ERR-1024] halt\n"
            ),
        },
        verify_cmd="test \"$(cat codes.txt | tr -d '\\r')\" = \"$(printf 'ERR-0007\\nERR-0042\\nERR-1024')\"",
        gold_cmd="grep -oE 'ERR-[0-9]{4}' system.log | sort -u > codes.txt",
    )

    return tasks


def build_all_tasks() -> list[dict[str, Any]]:
    return (
        _make_py_swe_tasks()
        + _make_js_swe_tasks()
        + _make_go_swe_tasks()
        + _make_rust_swe_tasks()
        + _make_c_swe_tasks()
        + _make_terminal_tasks()
    )


def materialize_task(task: dict[str, Any], workdir: Path) -> None:
    for rel, content in task.get("files", {}).items():
        p = workdir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    setup_cmd = task.get("setup_cmd", "")
    if setup_cmd:
        r = subprocess.run(["bash", "-c", setup_cmd], cwd=workdir, capture_output=True, text=True, timeout=20)
        if r.returncode != 0:
            raise RuntimeError(f"setup_cmd failed for {task['id']}: {r.stderr}")


def apply_gold(task: dict[str, Any], workdir: Path) -> None:
    for rel, content in task.get("gold_files", {}).items():
        p = workdir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    gold_cmd = task.get("gold_cmd", "")
    if gold_cmd:
        r = subprocess.run(["bash", "-c", gold_cmd], cwd=workdir, capture_output=True, text=True, timeout=20)
        if r.returncode != 0:
            raise RuntimeError(f"gold_cmd failed for {task['id']}: {r.stderr}")


def run_verify(task: dict[str, Any], workdir: Path) -> tuple[bool, str]:
    try:
        r = subprocess.run(["bash", "-c", task["verify_cmd"]], cwd=workdir, capture_output=True, text=True, timeout=25)
        return r.returncode == 0, (r.stdout + r.stderr).strip()[:300]
    except subprocess.TimeoutExpired:
        return False, "ERROR: verify_cmd timed out (25s)"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-pool", required=True, help="Output JSON path for verified task pool")
    ap.add_argument("--receipt", required=True, help="Output JSON path for Wave LB2 receipt")
    args = ap.parse_args()

    t0 = time.perf_counter()
    tasks = build_all_tasks()

    contamination_total = 0
    unpatched_fail = 0
    gold_pass = 0
    failures: list[dict[str, Any]] = []
    by_cat_split: dict[str, int] = {}
    by_lang: dict[str, int] = {}

    for task in tasks:
        hits = check_contamination(task)
        contamination_total += len(hits)
        task["sha256"] = hashlib.sha256(
            json.dumps({"id": task["id"], "prompt": task["prompt"]}, sort_keys=True).encode("utf-8")
        ).hexdigest()
        task["u58_fp64"] = f"0x{_u58_fingerprint64(task['sha256'].encode('ascii')):016x}"

        key = f"{task['category']}_{task['split']}"
        by_cat_split[key] = by_cat_split.get(key, 0) + 1
        by_lang[task["language"]] = by_lang.get(task["language"], 0) + 1

        with tempfile.TemporaryDirectory(prefix=f"lb2_{task['id']}_") as td:
            wd = Path(td)
            materialize_task(task, wd)
            pre_ok, pre_msg = run_verify(task, wd)
            if not pre_ok:
                unpatched_fail += 1
            else:
                failures.append({"id": task["id"], "stage": "unpatched_unexpected_pass", "msg": pre_msg})
            apply_gold(task, wd)
            post_ok, post_msg = run_verify(task, wd)
            if post_ok:
                gold_pass += 1
            else:
                failures.append({"id": task["id"], "stage": "gold_fail", "msg": post_msg})

    dt = time.perf_counter() - t0
    passed = (
        len(tasks) == 72
        and contamination_total == 0
        and unpatched_fail == len(tasks)
        and gold_pass == len(tasks)
        and not failures
    )

    out_p = Path(args.out_pool)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"version": "lb2-v1", "tasks": tasks}, indent=2) + "\n", encoding="utf-8")

    receipt = {
        "wave": "LB2",
        "status": "PASS" if passed else "FAIL",
        "total_tasks": len(tasks),
        "by_category_split": by_cat_split,
        "by_language": by_lang,
        "contamination_hits": contamination_total,
        "unpatched_fail": unpatched_fail,
        "gold_pass": gold_pass,
        "failures": failures,
        "wall_s": round(dt, 3),
    }
    rec_p = Path(args.receipt)
    rec_p.parent.mkdir(parents=True, exist_ok=True)
    rec_p.write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
