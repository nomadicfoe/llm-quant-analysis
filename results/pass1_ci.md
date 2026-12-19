### MBPP pass@1 with 95% intervals

| Variant | Kind | pass@1 | 95% interval | vs FP16 (paired) | McNemar p |
|---|---|---|---|---|---|
| finetuned_fp16 | model | 29.6% | 25.8 to 33.7 | - | - |
| finetuned_int8 | model | 30.0% | 26.2 to 34.2 | +0.4 pts [-1.0, +1.8] | 0.790 |
| finetuned_int4 | model | 23.0% | 19.5 to 26.9 | -6.6 pts [-10.2, -3.0] | 0.000 |
| mixed_top4 | model | 22.8% | 19.3 to 26.7 | - | - |
| mixed_top8 | model | 25.2% | 21.6 to 29.2 | - | - |
| finetuned_gptq4 | model | 27.4% | 23.7 to 31.5 | -2.2 pts [-5.4, +1.0] | 0.222 |
| fp16_bs8 | noise | 29.4% | 25.6 to 33.5 | -0.2 pts [-1.0, +0.4] | 1.000 |
| fp16_eager | harness | 25.4% | 21.8 to 29.4 | -4.2 pts [-6.0, -2.4] | 0.000 |
