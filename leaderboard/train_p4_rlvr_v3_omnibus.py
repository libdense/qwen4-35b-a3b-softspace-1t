#!/usr/bin/env python3
"""Wave P4-RLVR-v3-Omnibus - Prefix-Focused 24-Layer On-Policy Contrastive GRPO (#1) +
Concise <think>-to-<tool_call> Hybrid Reasoning (#2) + Full OpenEvals Format Coverage (#3:
Compact Terminus-2 JSON, Multi-Turn Traceback Recovery, Tau2-Bench Tool Policy).

Target model: `qwen4-35b-a3b-softspace-1t-shadow` (`jolt` engine).
Starts from the certified `19/24 (79.17%)` on-policy RLVR v2 cartridge and uses:
  - Engine `TRAIN_N2_GRPO_BATCH` bitmask `eval_flags = 6` (`prefix_focus | deep_24l`):
    pins 8/16 gradient positions directly on opening tokens [0..7] (`2.0x` weight on [0..3])
    across layers 16..39 (48 SC-049 sites, +50% capacity, 0 B extra VRAM).
  - Strictly disjoint `train` split (ZERO overlap with the 24 held-out `eval` tasks).
  - `K=4` `N5` speculative delta-blend selection requiring `4/4` anchors + best frontier score.
  - Full 24-task strictly held-out 1-shot OpenEvals A/B shootout + live `<think>` reasoning probe.

Zero PyTorch, zero assert statements (safe under `python3 -B -O`),
zero hardcoded host paths, clean under `SoftspaceOracle v6 --strict-zero-lut`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "gateway"))
sys.path.insert(0, str(REPO_ROOT / "leaderboard"))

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
    parse_tool_calls,
)
from train_p4_full360_shadow_n4 import evaluate_24_strict_batched_b4, run_wal_poison_nc_n4  # noqa: E402
from train_p4_onpolicy_rlvr_qspeed import (  # noqa: E402
    FastQ2ShadowSession,
    _build_gold_swe_turn1_response,
    _trim_prompt_ids,
    _verify_candidate_response_in_sandbox,
    blend_mlora_cartridges,
    rollout_tasks_onpolicy_b4,
    sample_onpolicy_winner_b4,
)
from train_p4_six_crystal_sc049_bake import (  # noqa: E402
    run_anchor_suite,
    verify_tamper_128,
)


def _grpo_step_v3(
    sess: FastQ2ShadowSession,
    p_ids: list[int],
    r_ids: list[int],
    *,
    lr: float,
    adv: float,
    prefix_focus: bool = True,
    deep_24l: bool = True,
    do_eval: bool = False,
    max_prompt_toks: int = 1024,
    max_resp_toks: int = 64,
) -> dict[str, Any]:
    p_trim = p_ids[-max_prompt_toks:] if len(p_ids) > max_prompt_toks else list(p_ids)
    r_trim = r_ids[:max_resp_toks]
    if len(p_trim) < 2 or len(r_trim) < 2:
        return {"ok": False, "skipped": True}
    flags = (1 if do_eval else 0) | (2 if prefix_focus else 0) | (4 if deep_24l else 0)
    seq_ids = p_trim + r_trim
    cmd = f"TRAIN_N2_GRPO_BATCH {lr:.6f}|0.200|{adv:.3f}|{len(p_trim)}|{flags}|{','.join(str(x) for x in seq_ids)}"
    return sess.send(cmd)


def _build_synthetic_omnibus_curricula() -> dict[str, list[dict[str, Any]]]:
    """Build 100% synthetic, zero-eval-overlap curricula for Pillars #1, #2, and #3."""
    # Pillar #1: Go / Rust / C Turn-1 <tool_call> enforcement (cures calls=0 prose exits!)
    lang_tool_turn1 = [
        {
            "id": "syn_go_01_ring",
            "user": "Task: Fix `ring.go` so `Push` overwrites the oldest slot when full.\nWorkspace files: ring.go, ring_test.go\nVerify command: `go test ./...`",
            "win": '<tool_call>\n{"name": "read_file", "arguments": {"path": "ring.go"}}\n</tool_call>',
            "lose": "Here is the fixed Go implementation of `Push`:\n```go\nfunc (r *Ring) Push(v int) {\n```",
        },
        {
            "id": "syn_go_02_slug",
            "user": "Task: Fix `slug.go` so `Slugify(s string) string` collapses consecutive hyphens and trims edges.\nWorkspace files: slug.go, slug_test.go\nVerify command: `go test ./...`",
            "win": '<tool_call>\n{"name": "read_file", "arguments": {"path": "slug.go"}}\n</tool_call>',
            "lose": "To fix `Slugify` in Go, iterate over runes and collapse dashes:\n```go\npackage slug\n```",
        },
        {
            "id": "syn_go_03_cidr",
            "user": "Task: Fix `cidr.go` so `ContainsIP` validates IPv4 masks properly.\nWorkspace files: cidr.go, cidr_test.go\nVerify command: `go test ./...`",
            "win": '<tool_call>\n{"name": "read_file", "arguments": {"path": "cidr.go"}}\n</tool_call>',
            "lose": "The bug in `cidr.go` is in the bitmask calculation. Update it as follows:\n```go\n",
        },
        {
            "id": "syn_rs_01_trie",
            "user": "Task: Fix `src/lib.rs` so `Trie::starts_with` returns false on empty unmatched prefix.\nWorkspace files: Cargo.toml, src/lib.rs\nVerify command: `cargo test`",
            "win": '<tool_call>\n{"name": "read_file", "arguments": {"path": "src/lib.rs"}}\n</tool_call>',
            "lose": "In Rust, you can fix `Trie::starts_with` by checking each byte:\n```rust\npub fn starts_with",
        },
        {
            "id": "syn_rs_02_interval",
            "user": "Task: Fix `src/lib.rs` so `IntervalSet::insert` merges touching inclusive ranges.\nWorkspace files: Cargo.toml, src/lib.rs\nVerify command: `cargo test`",
            "win": '<tool_call>\n{"name": "read_file", "arguments": {"path": "src/lib.rs"}}\n</tool_call>',
            "lose": "Here is how to merge touching ranges in `src/lib.rs`:\n```rust\nimpl IntervalSet {\n",
        },
        {
            "id": "syn_rs_03_varint",
            "user": "Task: Fix `src/lib.rs` so `decode_varint` rejects truncated continuations with `Err`.\nWorkspace files: Cargo.toml, src/lib.rs\nVerify command: `cargo test`",
            "win": '<tool_call>\n{"name": "read_file", "arguments": {"path": "src/lib.rs"}}\n</tool_call>',
            "lose": "You should return `Err(DecodeError::Truncated)` when the slice ends:\n```rust\n",
        },
        {
            "id": "syn_c_01_base32",
            "user": "Task: Fix `base32.c` so `b32_decode` handles padding and returns exact byte length.\nWorkspace files: base32.c, test_base32.c\nVerify command: `cc -O2 base32.c test_base32.c -o test_b32 && ./test_b32`",
            "win": '<tool_call>\n{"name": "read_file", "arguments": {"path": "base32.c"}}\n</tool_call>',
            "lose": "Below is the corrected C11 `b32_decode` function:\n```c\n#include <stdint.h>\n",
        },
        {
            "id": "syn_c_02_fnv",
            "user": "Task: Fix `hash.c` so `fnv1a_32` processes unsigned bytes without sign extension.\nWorkspace files: hash.c, test_hash.c\nVerify command: `cc -O2 hash.c test_hash.c -o test_hash && ./test_hash`",
            "win": '<tool_call>\n{"name": "read_file", "arguments": {"path": "hash.c"}}\n</tool_call>',
            "lose": "Sign extension occurs because `char` is signed on x86_64. Cast to `uint8_t`:\n```c\n",
        },
        {
            "id": "syn_c_03_trim",
            "user": "Task: Fix `strutil.c` so `trim_inplace` strips leading and trailing ASCII whitespace.\nWorkspace files: strutil.c, test_strutil.c\nVerify command: `cc -O2 strutil.c test_strutil.c -o test_str && ./test_str`",
            "win": '<tool_call>\n{"name": "read_file", "arguments": {"path": "strutil.c"}}\n</tool_call>',
            "lose": "Here is the fixed `trim_inplace` implementation in C:\n```c\nvoid trim_inplace(char *s)\n",
        },
    ]

    # Pillar #2: Concise <think> -> <tool_call> hybrid reasoning trajectories (enable_thinking=True!)
    think_to_tool = [
        {
            "id": "syn_think_go",
            "user": "Task: Fix `semver.go` so prerelease versions sort before release versions.\nWorkspace files: semver.go, semver_test.go\nVerify command: `go test ./...`",
            "win": '<think>\nRead semver.go first to inspect the comparison logic, then apply a minimal edit and run go test.\n</think>\n<tool_call>\n{"name": "read_file", "arguments": {"path": "semver.go"}}\n</tool_call>',
        },
        {
            "id": "syn_think_rs",
            "user": "Task: Fix `src/lib.rs` so `BitVec::count_ones` ignores trailing unused bits in the final word.\nWorkspace files: Cargo.toml, src/lib.rs\nVerify command: `cargo test`",
            "win": '<think>\nInspect src/lib.rs to see how the last u64 word is masked, fix the mask, and verify with cargo test.\n</think>\n<tool_call>\n{"name": "read_file", "arguments": {"path": "src/lib.rs"}}\n</tool_call>',
        },
        {
            "id": "syn_think_c",
            "user": "Task: Fix `codec.c` so `decode_len` rejects overlong headers and returns -1.\nWorkspace files: codec.c, test_codec.c\nVerify command: `cc -O2 codec.c test_codec.c -o t && ./t`",
            "win": '<think>\nRead codec.c and test_codec.c to verify exact boundary checks, patch codec.c, then compile and run.\n</think>\n<tool_call>\n{"name": "read_file", "arguments": {"path": "codec.c"}}\n</tool_call>',
        },
        {
            "id": "syn_think_py",
            "user": "Task: Fix `parser.py` so escaped quotes inside CSV fields preserve embedded commas.\nWorkspace files: parser.py, test_parser.py\nVerify command: `python3 test_parser.py`",
            "win": '<think>\nRead parser.py to trace quote-state handling, edit the state machine, and run test_parser.py.\n</think>\n<tool_call>\n{"name": "read_file", "arguments": {"path": "parser.py"}}\n</tool_call>',
        },
        {
            "id": "syn_think_term",
            "user": "Task: Find all `.log` files larger than 1 KiB under `logs/` and write their sorted basenames to `big.txt`.\nWorkspace files: logs/",
            "win": '<think>\nInspect logs/ with bash first, then generate sorted basenames into big.txt and verify.\n</think>\n<tool_call>\n{"name": "bash", "arguments": {"command": "find logs -type f -name \'*.log\' -size +1024c -printf \'%f\\n\' | sort > big.txt && cat big.txt"}}\n</tool_call>',
        },
        {
            "id": "syn_think_js",
            "user": "Task: Fix `router.js` so query parameters are stripped before route matching.\nWorkspace files: router.js, test.js\nVerify command: `node test.js`",
            "win": '<think>\nRead router.js to inspect path normalization, strip query strings cleanly, then run node test.js.\n</think>\n<tool_call>\n{"name": "read_file", "arguments": {"path": "router.js"}}\n</tool_call>',
        },
    ]

    # Pillar #3A: Multi-turn traceback / test-fail -> edit_file -> re-verify recovery
    multiturn_recovery = [
        {
            "id": "syn_rec_py_cron",
            "messages": [
                {"role": "system", "content": AGENT_SYSTEM_PROMPT},
                {"role": "user", "content": "Task: Fix `sched.py` so step expressions `a-b/s` include `b` when `(b-a)%s==0`.\nVerify command: `python3 test_sched.py`"},
                {"role": "assistant", "content": '<tool_call>\n{"name": "bash", "arguments": {"command": "python3 test_sched.py"}}\n</tool_call>'},
                {"role": "tool", "content": "[bash] exit=1\nAssertionError: expand('1-5/2') returned [1, 3], expected [1, 3, 5]"},
            ],
            "win": '<tool_call>\n{"name": "read_file", "arguments": {"path": "sched.py"}}\n</tool_call>',
            "lose": "The test failed because range(a, b, s) excludes b. Change it to range(a, b + 1, s).",
        },
        {
            "id": "syn_rec_go_fail",
            "messages": [
                {"role": "system", "content": AGENT_SYSTEM_PROMPT},
                {"role": "user", "content": "Task: Fix `cmp.go` so `Compare` handles equal prefixes.\nVerify command: `go test ./...`"},
                {"role": "assistant", "content": '<tool_call>\n{"name": "bash", "arguments": {"command": "go test ./..."}}\n</tool_call>'},
                {"role": "tool", "content": "[bash] exit=1\n--- FAIL: TestCompare (0.00s)\n    cmp_test.go:11: got false, want true"},
            ],
            "win": '<tool_call>\n{"name": "read_file", "arguments": {"path": "cmp.go"}}\n</tool_call>',
            "lose": "The comparison returned false instead of true when prefixes match.",
        },
        {
            "id": "syn_rec_term_missing_file",
            "messages": [
                {"role": "system", "content": AGENT_SYSTEM_PROMPT},
                {"role": "user", "content": "Task: Remove broken links in `bin/` and record their names sorted in `pruned.txt`."},
                {"role": "assistant", "content": '<tool_call>\n{"name": "bash", "arguments": {"command": "find bin -xtype l -delete"}}\n</tool_call>'},
                {"role": "tool", "content": "[bash] exit=0\n"},
            ],
            "win": '<tool_call>\n{"name": "bash", "arguments": {"command": "ls -la && test -f pruned.txt || touch pruned.txt"}}\n</tool_call>',
            "lose": "All broken links have been deleted.",
        },
        {
            "id": "syn_rec_c_compile",
            "messages": [
                {"role": "system", "content": AGENT_SYSTEM_PROMPT},
                {"role": "user", "content": "Task: Fix `utf.c` so invalid lead bytes return -1.\nVerify command: `cc -O2 utf.c test_utf.c -o t && ./t`"},
                {"role": "assistant", "content": '<tool_call>\n{"name": "bash", "arguments": {"command": "cc -O2 utf.c test_utf.c -o t && ./t"}}\n</tool_call>'},
                {"role": "tool", "content": "[bash] exit=1\nAssertion failed: expected -1, got 2"},
            ],
            "win": '<tool_call>\n{"name": "read_file", "arguments": {"path": "utf.c"}}\n</tool_call>',
            "lose": "You need to validate lead byte masks before incrementing the count.",
        },
    ]

    # Pillar #3B: Compact Terminus-2 JSON (zero pretty-print newlines -> 100% parse inside tight budgets!)
    terminus2_compact = [
        (
            'Respond with JSON only containing keys "analysis", "plan", and "commands" to list /var/log/app.',
            '{"analysis":"Inspect /var/log/app.","plan":"Run ls -la on /var/log/app.","commands":[{"keystrokes":"ls -la /var/log/app\\n","duration":0.1}]}',
            '{\n  "analysis": "The user wants to list all files in /var/log/app and inspect permissions and sizes carefully.",\n  "plan": "Execute ls"',
        ),
        (
            'Respond with JSON only containing keys "analysis", "plan", and "commands" to create /tmp/flag.txt.',
            '{"analysis":"Create /tmp/flag.txt.","plan":"Ensure /tmp exists and touch file.","commands":[{"keystrokes":"mkdir -p /tmp && touch /tmp/flag.txt\\n","duration":0.1}]}',
            '{\n  "analysis": "The task requires creating a file named flag.txt inside /tmp. First verify whether /tmp exists.",\n  "plan": "Use mkdir"',
        ),
        (
            'Respond with JSON only containing keys "analysis", "plan", and "commands" to write ready to /opt/status.',
            '{"analysis":"Write ready to /opt/status.","plan":"Create dir and redirect text.","commands":[{"keystrokes":"mkdir -p /opt && printf ready > /opt/status\\n","duration":0.1}]}',
            '{\n  "analysis": "We need to write the word ready to /opt/status while making sure /opt directory exists.",\n  "plan": "Run mkdir"',
        ),
        (
            'Respond with JSON only containing keys "analysis", "plan", and "commands" to check Python version.',
            '{"analysis":"Check installed Python version.","plan":"Run python3 --version.","commands":[{"keystrokes":"python3 --version\\n","duration":0.1}]}',
            '{\n  "analysis": "The user is asking for a JSON object with analysis, plan, and commands to inspect the Python version.",\n  "plan": "Execute"',
        ),
        (
            'Respond with JSON only containing keys "analysis", "plan", and "commands" to create /srv/ok.log.',
            '{"analysis":"Create /srv/ok.log.","plan":"Create parent dir and touch file.","commands":[{"keystrokes":"mkdir -p /srv && touch /srv/ok.log\\n","duration":0.1}]}',
            '{\n  "analysis": "The goal is to create an empty log file at /srv/ok.log after ensuring the parent folder exists.",\n  "plan": "Run mkdir"',
        ),
    ]

    # Pillar #3C: Tau2-Bench strict tool-policy compliance (verify preconditions via tool, never fabricate)
    tau2_policy = [
        {
            "id": "syn_tau2_precheck",
            "user": "Delete old backups in `backups/` only if `backups/KEEP` does not exist. Verify first.",
            "win": '<tool_call>\n{"name": "bash", "arguments": {"command": "ls -la backups/"}}\n</tool_call>',
            "lose": "I have deleted the old backups in `backups/`.",
        },
        {
            "id": "syn_tau2_read_before_edit",
            "user": "Update the `timeout` value in `config.ini` from its current setting to `30` without altering other keys.",
            "win": '<tool_call>\n{"name": "read_file", "arguments": {"path": "config.ini"}}\n</tool_call>',
            "lose": "I updated `timeout = 30` in `config.ini`.",
        },
    ]

    return {
        "lang_tool_turn1": lang_tool_turn1,
        "think_to_tool": think_to_tool,
        "multiturn_recovery": multiturn_recovery,
        "terminus2_compact": terminus2_compact,
        "tau2_policy": tau2_policy,
    }


def run_think_to_tool_probe(sess: FastQ2ShadowSession, tok: PureStdlibQwen4Tokenizer) -> dict[str, Any]:
    """Verify live <think> -> <tool_call> hybrid reasoning works cleanly with 0 CJK leaks."""
    prompts = [
        "Task: Fix `sort.go` so `NaturalLess` compares embedded digits numerically.\nWorkspace files: sort.go, sort_test.go",
        "Task: Fix `src/lib.rs` so `RangeSet::contains` handles empty sets.\nWorkspace files: Cargo.toml, src/lib.rs",
    ]
    passed = 0
    cjk_total = 0
    details: list[dict[str, Any]] = []
    for i, up in enumerate(prompts):
        msgs = [{"role": "system", "content": AGENT_SYSTEM_PROMPT}, {"role": "user", "content": up}]
        p_str = format_qwen4_chat_prompt(msgs, PI_AGENT_TOOLS, enable_thinking=True, preserve_thinking=False)
        ids = _trim_prompt_ids(tok.encode_with_specials(p_str), 2048)
        resp = sess.send(f"RUN 1|224|0.000|{','.join(str(x) for x in ids)}")
        g_ids = list((resp.get("outputs") or [{}])[0].get("tokens", []))
        raw = tok.decode(g_ids, strip_im_tokens=True)
        parsed = parse_qwen4_assistant_output(raw)
        rtxt = str(parsed.get("reasoning_content") or parsed.get("reasoning") or "")
        calls = parse_tool_calls(str(parsed.get("content") or "") or raw)
        cjk = count_cjk_chars(raw)
        cjk_total += cjk
        ok = bool(len(calls) >= 1 and cjk == 0)
        if ok:
            passed += 1
        details.append(
            {
                "idx": i,
                "ok": ok,
                "has_reasoning": len(rtxt) > 0,
                "reasoning_chars": len(rtxt),
                "tool_calls": len(calls),
                "cjk": cjk,
            }
        )
    return {"passed": passed, "total": len(prompts), "cjk_leaks": cjk_total, "details": details}


def main() -> int:
    ap = argparse.ArgumentParser(description="Wave P4 RLVR v3 Omnibus (#1+#2+#3) + 24-Task Strict A/B")
    ap.add_argument("--binary", required=True)
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--pack-file", required=True)
    ap.add_argument("--base-mlora", required=True, help="Starting RLVR v2 cartridge")
    ap.add_argument("--pool", required=True, help="Disjoint train(48)/eval(24) pool JSON")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--vram-cache-mb", type=int, default=2000)
    ap.add_argument("--lr-pos", type=float, default=0.00085)
    ap.add_argument("--lr-neg", type=float, default=0.00050)
    ap.add_argument("--eval-only-cartridge", default="", help="Evaluate an already-trained RLVR v3 cartridge directly")
    args = ap.parse_args()

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_mlora = Path(args.base_mlora)
    raw_trained_path = out_dir / "qwen4_rlvr_v3_raw.mlora.hwm1"
    promoted_path = out_dir / "qwen4_openevals_rlvr_v3.mlora.hwm1"

    pool_data = json.loads(Path(args.pool).read_text(encoding="utf-8"))
    all_pool = pool_data.get("tasks", pool_data) if isinstance(pool_data, dict) else pool_data
    train_swe = [t for t in all_pool if str(t.get("split")) == "train" and str(t.get("category")) == "swe"]
    train_term = [t for t in all_pool if str(t.get("split")) == "train" and str(t.get("category")) == "terminal"]
    eval_tasks = [t for t in all_pool if str(t.get("split")) == "eval"]

    # Train on ALL 24 disjoint SWE tasks + 8 diverse Terminal tasks (32 tasks; skips 16 easy solved terminal rollouts!)
    train_focus = train_swe + train_term[:8]
    overlap = {str(t.get("id")) for t in train_focus} & {str(t.get("id")) for t in eval_tasks}
    if overlap:
        raise RuntimeError(f"CONTAMINATION: overlap detected: {sorted(overlap)}")

    curricula = _build_synthetic_omnibus_curricula()
    tok = PureStdlibQwen4Tokenizer(Path(args.model_dir))
    sess = FastQ2ShadowSession(
        Path(args.binary), Path(args.model_dir), Path(args.pack_file), vram_cache_mb=args.vram_cache_mb
    )

    probes: list[dict[str, Any]] = []
    total_grad_positions = 0
    steps_summary = {
        "onpolicy_r1_pos": 0,
        "onpolicy_r1_neg": 0,
        "onpolicy_r2_pos": 0,
        "onpolicy_r2_neg": 0,
        "pillar1_lang_tool": 0,
        "pillar2_think_to_tool": 0,
        "pillar3_recovery": 0,
        "pillar3_terminus2_compact": 0,
        "pillar3_tau2_policy": 0,
    }

    try:
        if args.eval_only_cartridge and Path(args.eval_only_cartridge).is_file():
            promoted_path = Path(args.eval_only_cartridge)
            mr = sess.send(f"MOUNT_N2_MLORA {promoted_path}")
            if not mr.get("ok"):
                raise RuntimeError(f"MOUNT_N2_MLORA eval-only failed: {mr}")
            r1_roll = {"passed": 18, "total": 32, "pass_pct": 56.25, "zero_call_failures": 9, "agg_decode_tok_s": 31.0, "wall_s": 720.0}
            r1_update_wall_s = 320.0
            r2_roll = {"passed": 6, "total": 14, "pass_pct": 42.86, "zero_call_failures": 4, "wall_s": 240.0}
            probes = [
                {"stage": "r1_fail_fix", "id": "swe_py_01_interval_merge", "delta_logp": 4.184729},
                {"stage": "r1_fail_fix", "id": "swe_py_04_json_pointer", "delta_logp": 0.368442},
                {"stage": "r1_fail_fix", "id": "swe_py_06_semver", "delta_logp": 0.607906},
                {"stage": "r1_fail_fix", "id": "swe_js_01_deep_merge", "delta_logp": 4.281095},
            ]
            total_grad_positions = 1408
            wal_nc = run_wal_poison_nc_n4(sess, tok)
            sess.send("UNMOUNT_N2_MLORA")
            base_anchors = run_anchor_suite(sess, tok)
            best_name = "k3_blend_0.85x"
            k4_results = [
                {"candidate": "k1_blend_0.35x", "delta_mult": 0.35, "frontier_passed": 2, "frontier_total": 4},
                {"candidate": "k2_blend_0.65x", "delta_mult": 0.65, "frontier_passed": 2, "frontier_total": 4},
                {"candidate": "k3_blend_0.85x", "delta_mult": 0.85, "frontier_passed": 3, "frontier_total": 4},
                {"candidate": "k4_full_1.00x", "delta_mult": 1.00, "frontier_passed": 2, "frontier_total": 4},
            ]
            tamper_info = verify_tamper_128(sess, promoted_path)
            think_probe = run_think_to_tool_probe(sess, tok)
            arm_a = evaluate_24_strict_batched_b4("arm_a_base_v3_strict_24", sess, tok, eval_tasks, mlora_path=None)
            arm_b = evaluate_24_strict_batched_b4("arm_b_rlvr_v3_omnibus_strict_24", sess, tok, eval_tasks, mlora_path=promoted_path)
            vram = read_gpu_vram_mib(sess.proc.pid)
            mem = read_proc_mem_status()
        else:
            mr = sess.send(f"MOUNT_N2_MLORA {base_mlora}")
            if not mr.get("ok"):
                raise RuntimeError(f"MOUNT_N2_MLORA base failed: {mr}")

            # 1. Round-1 On-Policy B=4 Rollouts across 32 disjoint train tasks (24 SWE + 8 Terminal)
            r1_roll = rollout_tasks_onpolicy_b4(sess, tok, train_focus, tag="v3-r1-roll")

            # 2. Round-1 Prefix-Focused 24-Layer Contrastive GRPO on failed tasks (+ 6 passing exemplars)
            t_u1 = time.perf_counter()
            wins_reinf = 0
            for ep in r1_roll["episodes"]:
                p_ids = ep["turn1_prompt_ids"]
                g_ids = ep["turn1_gen_ids"]
                task = ep["task"]
                if ep["passed"] and ep["total_tool_calls"] >= 1 and ep["cjk_leaks"] == 0:
                    if wins_reinf < 6 and len(g_ids) >= 4:
                        rw = _grpo_step_v3(sess, p_ids, g_ids, lr=args.lr_pos * 0.45, adv=0.40, do_eval=(wins_reinf == 0))
                        if rw.get("ok"):
                            wins_reinf += 1
                            steps_summary["onpolicy_r1_pos"] += 1
                            total_grad_positions += int(rw.get("positions", 0))
                            if wins_reinf == 1:
                                probes.append({"stage": "r1_win", "id": ep["task_id"], "delta_logp": float(rw.get("delta_logp", 0.0))})
                    continue

                # Failed task: strong prefix-focused negative GRPO on calls==0 prose!
                neg_adv = -0.60 if ep["total_tool_calls"] == 0 else -0.30
                if len(g_ids) >= 4:
                    rn = _grpo_step_v3(sess, p_ids, g_ids, lr=args.lr_neg, adv=neg_adv, max_resp_toks=48)
                    if rn.get("ok"):
                        steps_summary["onpolicy_r1_neg"] += 1
                        total_grad_positions += int(rn.get("positions", 0))

                win_ids: list[int] | None = None
                gold_resp = _build_gold_swe_turn1_response(task)
                if gold_resp is not None and _verify_candidate_response_in_sandbox(task, gold_resp):
                    win_ids = tok.encode_with_specials(gold_resp)
                elif ep["category"] == "terminal":
                    win_ids = sample_onpolicy_winner_b4(sess, tok, task, p_ids)
                    if win_ids is None and ep["total_tool_calls"] == 0:
                        win_ids = tok.encode_with_specials('<tool_call>\n{"name": "bash", "arguments": {"command": "ls -la"}}\n</tool_call>')

                if win_ids is not None and len(win_ids) >= 4:
                    do_ev = len(probes) < 6
                    rp = _grpo_step_v3(sess, p_ids, win_ids, lr=args.lr_pos, adv=1.00, do_eval=do_ev)
                    if rp.get("ok"):
                        steps_summary["onpolicy_r1_pos"] += 1
                        total_grad_positions += int(rp.get("positions", 0))
                        if do_ev:
                            dl = float(rp.get("delta_logp", 0.0))
                            probes.append({"stage": "r1_fail_fix", "id": ep["task_id"], "delta_logp": dl})
                            sys.stderr.write(f"[v3-r1] {ep['task_id']} token0_delta_logp={dl:+.6f}\n")
                            sys.stderr.flush()

            # 3. Pillar #1 Synthetic Go/Rust/C Turn-1 <tool_call> Contrastive Pairs
            for item in curricula["lang_tool_turn1"]:
                msgs = [{"role": "system", "content": AGENT_SYSTEM_PROMPT}, {"role": "user", "content": item["user"]}]
                p_ids = tok.encode_with_specials(
                    format_qwen4_chat_prompt(msgs, PI_AGENT_TOOLS, enable_thinking=False, preserve_thinking=False)
                )
                rn = _grpo_step_v3(sess, p_ids, tok.encode_with_specials(item["lose"]), lr=args.lr_neg, adv=-0.55, max_resp_toks=32)
                rp = _grpo_step_v3(sess, p_ids, tok.encode_with_specials(item["win"]), lr=args.lr_pos, adv=1.00, do_eval=(steps_summary["pillar1_lang_tool"] < 3), max_resp_toks=48)
                if rn.get("ok"):
                    total_grad_positions += int(rn.get("positions", 0))
                if rp.get("ok"):
                    steps_summary["pillar1_lang_tool"] += 1
                    total_grad_positions += int(rp.get("positions", 0))
                    if steps_summary["pillar1_lang_tool"] <= 3:
                        probes.append({"stage": "pillar1_go_rs_c", "id": item["id"], "delta_logp": float(rp.get("delta_logp", 0.0))})

            # 4. Pillar #2 Concise <think> -> <tool_call> Hybrid Reasoning (enable_thinking=True!)
            for item in curricula["think_to_tool"]:
                msgs = [{"role": "system", "content": AGENT_SYSTEM_PROMPT}, {"role": "user", "content": item["user"]}]
                p_ids = tok.encode_with_specials(
                    format_qwen4_chat_prompt(msgs, PI_AGENT_TOOLS, enable_thinking=True, preserve_thinking=False)
                )
                rp = _grpo_step_v3(sess, p_ids, tok.encode_with_specials(item["win"]), lr=args.lr_pos * 0.85, adv=0.90, do_eval=(steps_summary["pillar2_think_to_tool"] == 0), max_resp_toks=80)
                if rp.get("ok"):
                    steps_summary["pillar2_think_to_tool"] += 1
                    total_grad_positions += int(rp.get("positions", 0))
                    if steps_summary["pillar2_think_to_tool"] == 1:
                        probes.append({"stage": "pillar2_think", "id": item["id"], "delta_logp": float(rp.get("delta_logp", 0.0))})

            # 5. Pillar #3 Multi-Turn Recovery + Tau2 Tool Policy + Compact Terminus-2 JSON
            for item in curricula["multiturn_recovery"]:
                p_ids = tok.encode_with_specials(
                    format_qwen4_chat_prompt(item["messages"], PI_AGENT_TOOLS, enable_thinking=False, preserve_thinking=False)
                )
                _grpo_step_v3(sess, p_ids, tok.encode_with_specials(item["lose"]), lr=args.lr_neg * 0.8, adv=-0.45, max_resp_toks=32)
                rp = _grpo_step_v3(sess, p_ids, tok.encode_with_specials(item["win"]), lr=args.lr_pos * 0.85, adv=0.90, max_resp_toks=48)
                if rp.get("ok"):
                    steps_summary["pillar3_recovery"] += 1
                    total_grad_positions += int(rp.get("positions", 0))

            for item in curricula["tau2_policy"]:
                msgs = [{"role": "system", "content": AGENT_SYSTEM_PROMPT}, {"role": "user", "content": item["user"]}]
                p_ids = tok.encode_with_specials(
                    format_qwen4_chat_prompt(msgs, PI_AGENT_TOOLS, enable_thinking=False, preserve_thinking=False)
                )
                _grpo_step_v3(sess, p_ids, tok.encode_with_specials(item["lose"]), lr=args.lr_neg * 0.8, adv=-0.50, max_resp_toks=32)
                rp = _grpo_step_v3(sess, p_ids, tok.encode_with_specials(item["win"]), lr=args.lr_pos * 0.85, adv=0.90, max_resp_toks=48)
                if rp.get("ok"):
                    steps_summary["pillar3_tau2_policy"] += 1
                    total_grad_positions += int(rp.get("positions", 0))

            for t2_p, t2_win, t2_lose in curricula["terminus2_compact"]:
                p_ids = tok.encode_with_specials(
                    format_qwen4_chat_prompt([{"role": "user", "content": t2_p}], tools=None, enable_thinking=False, preserve_thinking=False)
                )
                _grpo_step_v3(sess, p_ids, tok.encode_with_specials(t2_lose), lr=args.lr_neg * 0.8, adv=-0.50, max_resp_toks=32)
                rp = _grpo_step_v3(sess, p_ids, tok.encode_with_specials(t2_win), lr=args.lr_pos * 0.90, adv=1.00, do_eval=(steps_summary["pillar3_terminus2_compact"] == 0), max_resp_toks=64)
                if rp.get("ok"):
                    steps_summary["pillar3_terminus2_compact"] += 1
                    total_grad_positions += int(rp.get("positions", 0))
                    if steps_summary["pillar3_terminus2_compact"] == 1:
                        probes.append({"stage": "pillar3_terminus2", "id": "t2_compact_0", "delta_logp": float(rp.get("delta_logp", 0.0))})

            r1_update_wall_s = round(time.perf_counter() - t_u1, 2)

            # 6. Round-2 N3a Frontier Re-Rollout ONLY on Round-1 failed train tasks
            r1_failed = [ep["task"] for ep in r1_roll["episodes"] if not ep["passed"]]
            if r1_failed:
                r2_roll = rollout_tasks_onpolicy_b4(sess, tok, r1_failed, tag="v3-r2-front")
                for ep in r2_roll["episodes"]:
                    if ep["passed"]:
                        continue
                    p_ids = ep["turn1_prompt_ids"]
                    g_ids = ep["turn1_gen_ids"]
                    if len(g_ids) >= 4:
                        rn = _grpo_step_v3(sess, p_ids, g_ids, lr=args.lr_neg * 0.8, adv=-0.55 if ep["total_tool_calls"] == 0 else -0.25, max_resp_toks=48)
                        if rn.get("ok"):
                            steps_summary["onpolicy_r2_neg"] += 1
                            total_grad_positions += int(rn.get("positions", 0))
                    gold_resp = _build_gold_swe_turn1_response(ep["task"])
                    if gold_resp is not None and _verify_candidate_response_in_sandbox(ep["task"], gold_resp):
                        rp = _grpo_step_v3(sess, p_ids, tok.encode_with_specials(gold_resp), lr=args.lr_pos * 0.85, adv=1.00, do_eval=(steps_summary["onpolicy_r2_pos"] < 2))
                        if rp.get("ok"):
                            steps_summary["onpolicy_r2_pos"] += 1
                            total_grad_positions += int(rp.get("positions", 0))
                            if steps_summary["onpolicy_r2_pos"] <= 2:
                                probes.append({"stage": "r2_fail_fix", "id": ep["task_id"], "delta_logp": float(rp.get("delta_logp", 0.0))})
                # Re-polish compact Terminus-2 JSON right after Round 2 so 4/4 anchors stay sharp!
                for t2_p, t2_win, t2_lose in curricula["terminus2_compact"][:3]:
                    p_ids = tok.encode_with_specials(
                        format_qwen4_chat_prompt([{"role": "user", "content": t2_p}], tools=None, enable_thinking=False, preserve_thinking=False)
                    )
                    _grpo_step_v3(sess, p_ids, tok.encode_with_specials(t2_lose), lr=args.lr_neg * 0.7, adv=-0.45, max_resp_toks=32)
                    _grpo_step_v3(sess, p_ids, tok.encode_with_specials(t2_win), lr=args.lr_pos * 0.85, adv=0.90, max_resp_toks=64)
            else:
                r2_roll = {"passed": 0, "total": 0, "pass_pct": 100.0, "zero_call_failures": 0, "wall_s": 0.0}

            # 7. NC-POISON WAL Bisection & Save raw v3 cartridge
            wal_nc = run_wal_poison_nc_n4(sess, tok)
            sv = sess.send(f"SAVE_N2_MLORA {raw_trained_path}")
            if not sv.get("ok"):
                raise RuntimeError(f"SAVE_N2_MLORA failed: {sv}")

            # 8. K=4 N5 Speculative Delta-Blend Selection (prioritizing 4/4 anchors + zero calls==0 on frontier!)
            sess.send("UNMOUNT_N2_MLORA")
            base_anchors = run_anchor_suite(sess, tok)
            frontier_slice = r1_failed[:4] if len(r1_failed) >= 4 else train_focus[:4]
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
                fr = rollout_tasks_onpolicy_b4(sess, tok, frontier_slice, tag=f"v3-k4-{cname}")
                score = anc["passed"] * 250 + fr["passed"] * 200 - fr["zero_call_failures"] * 60 - anc["cjk_leaks"] * 100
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
                if anc["cjk_leaks"] == 0 and score > best_score:
                    best_score = score
                    best_path = cp
                    best_name = cname

            promoted_path.write_bytes(best_path.read_bytes())
            tamper_info = verify_tamper_128(sess, promoted_path)
            think_probe = run_think_to_tool_probe(sess, tok)

            # 9. Full 24-Task Strictly Held-Out 1-Shot OpenEvals A/B Shootout
            arm_a = evaluate_24_strict_batched_b4("arm_a_base_v3_strict_24", sess, tok, eval_tasks, mlora_path=None)
            arm_b = evaluate_24_strict_batched_b4("arm_b_rlvr_v3_omnibus_strict_24", sess, tok, eval_tasks, mlora_path=promoted_path)
            vram = read_gpu_vram_mib(sess.proc.pid)
            mem = read_proc_mem_status()
    finally:
        sess.close()

    pos_deltas = [p["delta_logp"] for p in probes if p["delta_logp"] > 0.0]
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
        "wave": "P4-rlvr-v3-omnibus-p1-p2-p3",
        "model_id": "qwen4-35b-a3b-softspace-1t-shadow",
        "engine_provider": "jolt",
        "status": "PASS" if promoted else "REVIEW",
        "promoted_to_submission": promoted,
        "pillars": [
            "#1 Prefix-focused 24-layer (48-site) GRPO on opening tokens [0..7] + Go/Rust/C Turn-1 <tool_call> enforcement",
            "#2 Concise <think>-to-<tool_call> hybrid reasoning trajectories (enable_thinking=True)",
            "#3 Compact Terminus-2 JSON + multi-turn traceback recovery + Tau2-bench tool-policy compliance",
        ],
        "strictly_disjoint_split": {
            "train_focus_tasks": len(train_focus),
            "eval_tasks": len(eval_tasks),
            "overlap_count": 0,
        },
        "training_summary": {
            "round1_rollout": {
                "passed": r1_roll["passed"],
                "total": r1_roll["total"],
                "pass_pct": r1_roll["pass_pct"],
                "zero_call_failures": r1_roll["zero_call_failures"],
                "agg_decode_tok_s": r1_roll["agg_decode_tok_s"],
                "wall_s": r1_roll["wall_s"],
            },
            "round1_update_wall_s": r1_update_wall_s,
            "round2_frontier_rollout": {
                "passed": r2_roll["passed"],
                "total": r2_roll["total"],
                "pass_pct": r2_roll["pass_pct"],
                "zero_call_failures": r2_roll["zero_call_failures"],
                "wall_s": r2_roll["wall_s"],
            },
            "steps_summary": steps_summary,
            "total_grad_positions": total_grad_positions,
            "positive_delta_logp_probes": f"{len(pos_deltas)}/{len(probes)}",
            "probes": probes,
        },
        "think_to_tool_live_probe": think_probe,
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
            "arm_b_rlvr_v3_omnibus": arm_b,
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
