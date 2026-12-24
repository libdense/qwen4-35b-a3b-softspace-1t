# peer review and ipr log: campaign 2 (waves p3 + p4 + p5)

## r0 -> r1: formal spine and wave p3 zero-contamination corpus

- proved `7/7` pure-kernel lean `4.37.1` theorems in `lean/WavesP3P5Proofs.lean` (`0 sorry`, `0` custom axioms, `0 native_decide`, `0 Mathlib`), bringing `qwen4-35b-a3b-softspace-1t` to `44/44` verified theorems.
- built `leaderboard/build_p3_six_crystal_corpus.py`: `360` original tasks (`60 x 6` crystals) + `360/360` exact `rg-ipr` contrastive pairs with `u58_task_id_overlap = 0` and `u58_shingle_overlap = 0` against all `72` tasks in `disjoint_agent_pool.json`, `sheaf-ipr H^1 == 0`, `128/128` `HWM1-Oracle160` tamper catch, and live concurrent homelab verification across `nuc1` (`x86_64`) and `orangepi5plus` (`aarch64`).

## r2 -> r3: wave p4 live gpu baking, defects caught & repaired, and strict a/b promotion

- built `leaderboard/train_p4_six_crystal_sc049_bake.py`: two-pass modified gram-schmidt `sc-049` projection achieved `3.73e-17` anchor leak and `2.12e-16` cross-crystal leak (`< 1e-12`) across all `6` crystals (`rank = 12`, `2` rank lanes per crystal) including `8/8` active last-4-layer math/lean4 sites projected orthogonally into crystal 6.
- live strict 1-shot a/b shootout on held-out multi-language swe + terminal tasks (`0` pulsar/shadow/vault): lifted combined 50/50 index by **`+25.00 pts`** (`62.5% -> 87.5%`, terminal `50% -> 100%`) while cutting generated tokens by `7.4%` (`4,021 -> 3,725`) and wall time by `25.8%` (`601.42 s -> 446.15 s`), with `0` cjk leaks and `0` anchor regression.
- caught and fixed two real defects during live execution:
  1. `run_wal_poison_bisection_nc` initially passed a 1-token response (`"0"`) to `TRAIN_N2_SEQ_GRPO`, which requires `>= 2` response tokens; updated to `"return 0;\n"` and re-verified live on rtx 3070 (`status: PASS`, `4` bisection probes, `n5_restore_memcmp_zero: true`).
  2. `qwen4_openai_harbor_server.py` checked only `chat_template_kwargs.enable_thinking` and ignored top-level `payload.enable_thinking`, causing request #4 of the `N_CONCURRENT=4` burst to spend its `64`-token budget inside `<think>`; fixed line 571 to honor both top-level and `chat_template_kwargs` flags, after which `N_CONCURRENT=4` passed `4/4` in `3.36 s`.

## r4: wave p5 gate-1 + gate-2 clean-room sign-off

- verified track a exact merge (`max_abs_forward_err = 1.43e-06 < 1e-4`), unmodified upstream `probe_chat.py --n 3` (`4/4` pass in `23.81 s`), live `N_CONCURRENT=4` coalescing (`4/4` pass in `3.36 s`), and live `pi 1.10.0` sse tool-call + `role: tool` roundtrip (`usage_seen: true`, `0` think leaks, `6,531 MiB <= 6,800 MiB`, `0 B` swap).
- updated both unsent openevals draft requests (`DRAFT_OPENEVALS_REQUEST.md` and `DRAFT_OPENEVALS_DSV41_REQUEST.md`) to reflect strict `--strict-openevals` compliance and verified campaign 1 + campaign 2 receipts.
- verdict: **approved for local commit**; awaiting explicit user push/publication approval and gemini 4 neon `colony_router_issue_push_signoff`.
