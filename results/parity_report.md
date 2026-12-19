| Variant | Bits | Loss | pass@1 | KL | Top-1 agree | New flags | Verdict |
|---|---|---|---|---|---|---|---|
| finetuned_int8 | 8 | +0.1% | +0.4 pts | 0.0006 | 99.5% | 0 | PASS (required) |
| finetuned_int4 | 4 | +15.5% | -6.6 pts | 0.0627 | 93.9% | 0 | FAIL |
| mixed_top4 | 4.67 | +10.4% | -6.8 pts | 0.0466 | 94.2% | 0 | FAIL |
| mixed_top8 | 5.33 | +6.9% | -4.4 pts | 0.0364 | 95.4% | 0 | FAIL |
| finetuned_gptq4 | 4 | +6.1% | -2.2 pts | 0.0246 | 97.3% | 0 | FAIL |

### Noise floor (FP16 vs itself, nothing quantized)

| Change | Kind | KL | Top-1 agree | Exact match | New flags |
|---|---|---|---|---|---|
| fp16_rerun | noise | 0.000000 | 100.00% | 100% | 0 |
| fp16_batched | noise | 0.000005 | 99.73% | - | - |
| fp16_eager | noise | 0.000009 | 100.00% | 100% | 0 |
| fp32_upcast | noise | 0.000004 | 100.00% | 100% | 0 |
| bf16 | reference | 0.000263 | 99.73% | 95% | 0 |

Floor = worst case over the `noise` rows: KL 0.000009, top-1 99.73%, new flags 0. Thresholds must allow at least 3x that.

| Threshold | Limit | Noise floor | Needed | Status |
|---|---|---|---|---|
| kl_mean | 0.005 | 9e-06 | 2.7e-05 | OK |
| top1_disagreement | 0.02 | 0.00266 | 0.00798 | OK |
| new_flags | 0 | 0 | 0 | OK |
| pass1_drop | 0.03 | 0.042 | 0.042 | TOO TIGHT |

### MBPP pass@1 with 95% intervals

| Variant | Kind | pass@1 | 95% interval | vs FP16 (paired) | McNemar p |
|---|---|---|---|---|---|
| finetuned_fp16 | model | 29.6% | 25.8 to 33.7 | - | - |
| finetuned_int8 | model | 30.0% | 26.2 to 34.2 | +0.4 pts [-1.0, +1.8] | 0.790 |
| finetuned_int4 | model | 23.0% | 19.5 to 26.9 | -6.6 pts [-10.2, -3.0] | 0.000 |
| mixed_top4 | model | 22.8% | 19.3 to 26.7 | - | - |
| mixed_top8 | model | 25.2% | 21.6 to 29.2 | - | - |
| finetuned_gptq4 | model | 27.4% | 23.7 to 31.5 | -2.2 pts [-5.4, +1.0] | 0.222 |
| fp16_eager | noise | 25.4% | 21.8 to 29.4 | -4.2 pts [-6.0, -2.4] | 0.000 |
| fp16_bs8 | noise | 29.4% | 25.6 to 33.5 | -0.2 pts [-1.0, +0.4] | 1.000 |
