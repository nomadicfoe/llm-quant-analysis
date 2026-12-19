| Variant | Bits | Loss | pass@1 | KL | Top-1 agree | New flags | Verdict |
|---|---|---|---|---|---|---|---|
| finetuned_int8 | 8 | +0.1% | +0.4 pts | 0.0006 | 99.5% | 0 | PASS (required) |
| finetuned_int4 | 4 | +15.5% | -6.6 pts | 0.0627 | 93.9% | 0 | FAIL |
| mixed_top4 | 4.67 | +10.4% | -6.8 pts | 0.0466 | 94.2% | 0 | FAIL |
| mixed_top8 | 5.33 | +6.9% | -4.4 pts | 0.0364 | 95.4% | 0 | FAIL |
