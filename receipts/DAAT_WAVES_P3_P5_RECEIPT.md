# daat receipt: campaign 2 (waves p3 + p4 + p5)

scope: zero-contamination 6-crystal corpus + live async homelab `HWM1-Oracle160` verification (`wave p3`), live gpu orthogonal `sc-049` 6-crystal weight baking + `k=4` `n5` lookahead soup + `o(log w)` wal poison bisection + strict 1-shot a/b promotion shootout (`wave p4`), and track a / track b openevals pre-submission certification with unmodified upstream `probe_chat.py`, live `N_CONCURRENT=4` coalescing, and live `pi 1.10.0` sse wire-protocol smoke tests (`wave p5`).

## 1. executive gate verdict

| gate | result | verified bare-silicon evidence |
| :--- | :--- | :--- |
| lean `4.37.1` formal spine | pass (`0 sorry`, `0` custom axioms, `0 native_decide`) | `lean/WavesP3P5Proofs.lean` (`7/7` theorems) + full `make lean` (`44/44` theorems in `qwen4-35b-a3b-softspace-1t`) |
| `SoftspaceOracle v6 --strict-zero-lut` | pass (`100%`, `purity=1.0`, `v=[]`, `bn=[]`) | `build_p3_six_crystal_corpus.py`, `train_p4_six_crystal_sc049_bake.py`, `verify_p5_openevals_submission.py`, `qwen4_openai_harbor_server.py`, `WavesP3P5Proofs.lean` |
| wave p3 corpus, `sheaf-ipr` & live homelab | pass (`577.28 ms`, `0` overlap) | `receipts/wave_p3_six_crystal_harvest.json`: `360` original tasks (`60 x 6` crystals), `360/360` exact `rg-ipr` pairs, `u58_shingle_overlap=0`, `h1_zero=true`, `128/128` `HWM1-Oracle160` tamper, live `nuc1` (`356.67 ms`) + `orangepi5plus` (`551.08 ms`, exact `x86_64 == aarch64` parity) |
| wave p4 orthogonal `sc-049` & quality armor | pass (`3.73e-17` anchor / `2.12e-16` cross leak) | `receipts/wave_p4_six_crystal_bake_and_ab.json`: `12` live gpu `TRAIN_N2_SEQ_GRPO` steps across `c1..c6`, `8/8` orthogonal math/lean4 `c6` sites, `nc-poison` isolated in `4` probes with `n5_restore_memcmp_zero=true`, `k=4` lookahead selected `k3_full_6crystal_0.50x` (`4/4` anchors), `128/128` tamper refusal, `0.4952 ms` hot-swap |
| wave p4 hard gate-2 strict 1-shot a/b | pass (**`+25.00 pts`**, `0` harness tricks) | base `62.5%` (`5/8`, `4,021` tok, `601.42 s`) -> 6-crystal baked **`87.5%`** (`7/8`: swe `3/4`, terminal **`4/4` `100%`**, `3,725` tok `-7.4%`, `446.15 s` `-25.8%`, `0` cjk leaks, `0 B` swap, `6,167 MiB` vram, `anchor_non_regression=true`) |
| wave p5 track a merge & peft export | pass (`max_abs_forward_err = 1.43e-06`) | `receipts/wave_p5_track_a_merge_export.json`: `160` lora tensors, `32` nonzero b sites, `imp3_mac32=0x15a9b727`, `70x` tighter than `< 1e-4` threshold |
| wave p5 live `probe_chat.py` + `N_CONCURRENT=4` + `pi 1.10.0` | pass (`54.78 s`, `6,531 MiB` vram, `0 B` swap) | `receipts/wave_p5_pi_and_concurrent_smoke.json`: upstream `probe_chat.py --n 3` `4/4` pass in `23.81 s`, `N_CONCURRENT=4` coalesced burst `4/4` pass in `3.36 s` (`391`, `Paris`, `1024`, `ls -a`), `pi 1.10.0` sse tool-call + `role: tool` roundtrip pass (`usage_seen=true`, `0` think leaks, `0` cjk leaks) |

## 2. strict openevals compliance and publication boundary

- every wave p4 a/b evaluation and wave p5 pre-submission test executed strictly under `--strict-openevals` (`0` server-side shadow sandbox, `0` prompt injection, `0` hidden retries, `1` forward pass per turn).
- both `leaderboard/DRAFT_OPENEVALS_REQUEST.md` and `softspace-local-ai/leaderboard_dsv41/DRAFT_OPENEVALS_DSV41_REQUEST.md` remain local unsent drafts (`published: false`).
- no `git push`, `hf upload`, or external pr/discussion submission has been executed.
