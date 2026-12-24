# Morning Overnight Report — Wave B5 4-Round Exact 40-Layer Chain-Rule Backprop (`qwen4-35b-a3b-softspace-1t-shadow`)

- **Status:** `PASS` (Strictly local staging — **ZERO `git push`, ZERO HF upload**)
- **Winning Cartridge:** `qwen4_exact40l_r3_075x.mlora.hwm1` (`r3_075x`)
- **Thinking 24-Task (`--think-cap 448`):** **`23/24` (`95.83%`)** | SWE `11/12` | Terminal `12/12` | CJK `0`
- **Non-Thinking 24-Task:** **`20/24` (`83.33%`)** | SWE `10/12` | Terminal `10/12` | CJK `0`
- **Anchor Preservation:** `4/4` | **128/128 Tamper:** `128/128` | **NC-POISON Payload `memcmp == 0`:** `True`
- **Track A BF16 Merge (`320` tensors):** `2.9802322387695312e-06` (`< 1e-4`)
- **54K+ `--kv-o1` Long-Context Needle:** `PASS` (`53993` tokens)
- **Wave P5 OpenEvals Smoke Gate:** `PASS`
- **Total Overnight Wall Time:** `13100.01 s` (`3.64 hrs`)

## Training Rounds Summary
| Round | Samples | Bins | AdamW Steps | Loss (Init -> Final) | Peak VRAM (MiB) | Swap (MiB) | Wall (s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `round_1` | 579 | 346 | 87 | 0.5696 -> 0.9012 | 6753.0 | 0.0 | 1805.03 |
| `round_2` | 489 | 658 | 165 | 0.2699 -> 0.3394 | 6755.0 | 0.0 | 3510.36 |
| `round_3` | 480 | 319 | 40 | 0.2865 -> 0.1312 | 6774.0 | 0.0 | 1684.6 |

## Round 4 `K = 6` `N5` Lookahead & Soup Certification
| Candidate | Anchors | Thinking 24 (`--think-cap 448`) | Non-Thinking 24 | CJK |
| :--- | :---: | :---: | :---: | :---: |
| `r3_100x` | 4/4 | 21/24 (87.5%) | 20/24 (83.33%) | 0 |
| `soup_r2_r3` | 4/4 | 22/24 (91.67%) | 21/24 (87.5%) | 0 |
| `r3_075x` | 4/4 | 23/24 (95.83%) | 20/24 (83.33%) | 0 |
| `r3_0625x` | 4/4 | 23/24 (95.83%) | 18/24 (75.0%) | 0 |
| `r2` | 4/4 | screened | screened | 0 |
| `r1` | 4/4 | screened | screened | 0 |
| `soup_r2_r3_075x` | 4/4 | 23/24 (95.83%) | 20/24 (83.33%) | 0 |
