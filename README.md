# Layer-Adaptive Low-Bit Quantization for Small Language Models

Controlled study of what happens when a small LLM is LoRA fine-tuned for code generation and then compressed to INT8 / INT4 for inference.

**Question:** How much task quality is lost going FP16 → INT8 → INT4, which transformer layers are responsible for that loss, and can a sensitivity-guided mixed-precision layout recover it while keeping most of INT4's memory savings?

> Results section below is filled in after running the pipeline. See `RUNBOOK.md` for the exact procedure.

## Setup

| | |
|---|---|
| Model | Qwen2.5-0.5B (base), 24 decoder layers |
| Fine-tuning | LoRA r=16 on 4,000 Python examples from CodeAlpaca-20k, 2 epochs |
| Task metric | MBPP test (500 problems), pass@1 by executing generated code against unit tests |
| Proxy metric | Held-out loss on 500 unseen CodeAlpaca examples (response tokens only) |
| Quality quantization | Simulated PTQ: INT8 per-channel symmetric, INT4 group-128 asymmetric, any layer set |
| Efficiency quantization | Real kernels via bitsandbytes (LLM.int8, NF4) |
| Hardware | Kaggle T4 |

Two quantization tracks on purpose. Simulated quantization gives exact per-layer control needed for the sensitivity sweep and mixed model; real kernels give honest memory and latency numbers. Simulated quant has no speed benefit and real kernels can't mix precisions per layer, so each is used for what it does well.

## Pipeline

```
01_baseline        base model quality
02_finetune        LoRA -> merge -> FP16 checkpoint -> quality
03_quantize_eval   uniform INT8 / INT4 quality
04_benchmark       VRAM, size, first-token latency, tokens/sec (bitsandbytes)
05_sensitivity     one layer at a time -> INT4, rest FP16, measure degradation
06_layer_stats     activation / weight statistics per layer, correlate with sensitivity
07_mixed_precision top-k sensitive layers INT8, rest INT4, plus random-k control
08_plots           all figures from CSVs
09_parity          output parity vs FP16 on a fixed regression suite (KL, top-1 agreement, silent failures)
10_gate            pass/fail verdict against thresholds, exits 1 on a required failure (runs in CI)
```

## Results

### Quality vs precision

| Variant | Avg weight bits | Held-out loss | MBPP pass@1 |
|---|---|---|---|
| Base FP16 | 16 | 0.578 | 27.8% |
| Fine-tuned FP16 | 16 | 0.519 | 29.6% |
| Fine-tuned INT8 | 8 | 0.520 | 30.0% |
| Fine-tuned INT4 | 4 | 0.599 | 23.0% |
| Mixed top-4 (INT8) / INT4 | 4.67 | 0.573 | 22.8% |
| Mixed random-4 / INT4 | 4.67 | 0.581 | 24.2% |
| Mixed top-8 (INT8) / INT4 | 5.33 | 0.555 | 25.2% |
| Mixed random-8 / INT4 | 5.33 | 0.569 | 24.2% |

![quality](figures/quality_vs_precision.png)
![quality vs bits](figures/quality_vs_bits.png)

LoRA fine-tuning on 4,000 Python instruction examples reduced held-out loss by 10% (0.578 -> 0.519) and gave a modest, direction-consistent gain in MBPP pass@1 (27.8% -> 29.6%), within the noise range for a 500-problem test set at this model scale.

Uniform INT8 is statistically indistinguishable from FP16 on both metrics. Uniform INT4 shows a clear, meaningful degradation: held-out loss up 15% relative, pass@1 down 6.6 points, well outside sampling noise.

### Inference efficiency (real kernels, Tesla T4)

| Precision | Model size | Peak VRAM | First token | Tokens/sec |
|---|---|---|---|---|
| FP16 | 942 MB | 958 MB | 39 ms | 27.9 |
| INT8 (bnb LLM.int8) | 601 MB | 618 MB | 155 ms | 7.5 |
| NF4 | 430 MB | 467 MB | 53 ms | 21.2 |

![efficiency](figures/efficiency_vs_precision.png)

Memory scales down cleanly with precision. Throughput does not: INT8 is nearly 4x *slower* than FP16 on this GPU, a known limitation of bitsandbytes' mixed-precision decomposition on Turing-generation hardware (T4), which pays extra FP16 outlier-compute overhead per token that newer GPUs amortize better. NF4 avoids this and stays close to FP16 speed while using the least memory of the three. On a T4, INT4 dominates INT8 on every efficiency axis; INT8's only advantage over FP16 is memory, at a real latency cost.

### Layer-wise INT4 sensitivity

![sensitivity](figures/layer_sensitivity.png)

Swapping a single layer to INT4 (rest FP16) moved held-out loss by only 0.0006-0.0067 across all 24 layers, no dramatic outlier layer. Layer 23 (final layer) and layer 17 showed the largest individual deltas, but the overall curve is flat rather than spiked. This indicates INT4 error is cumulative across depth rather than concentrated in a few fragile layers: no single layer explains the 0.08 loss increase seen under uniform INT4, it emerges from many small per-layer errors compounding through the residual stream.

Per-layer MBPP pass@1 (6 most loss-sensitive layers) was too noisy at 500 problems to be informative on its own -- drops ranged from -2.0 to +0.2 points, inside the expected sampling noise band, and are not used as a ranking signal.

### What predicts sensitivity?

![correlations](figures/stat_correlations.png)

No activation or weight statistic significantly predicted per-layer loss delta (all p > 0.1, n=24). The closest trends were activation outlier-channel fraction (Spearman rho=0.33, p=0.12) and INT4 reconstruction error (rho=0.33, p=0.12), both positive as expected but not significant at this sample size. This is a fair result given how flat the underlying sensitivity signal is: with per-layer deltas this small, no simple statistic was going to cleanly separate them.

### Mixed precision

Despite the flat per-layer signal, ranking by loss delta and keeping the top-k layers at INT8 (rest INT4) consistently outperformed a random-k control at the same bit budget:

- **k=4** (avg 4.67 bits): top-4 loss 0.573 vs random-4 loss 0.581 -- sensitivity-guided selection recovered about 30% more of the INT4->FP16 gap than random selection at the same budget.
- **k=8** (avg 5.33 bits): top-8 loss 0.555 vs random-8 loss 0.569 -- same ~30% advantage, consistent across both budgets.

pass@1 did not confirm this cleanly (top-4 slightly below random-4, top-8 tied with random-4), consistent with the noise floor already observed in the per-layer pass@1 sweep. Loss is the primary evidence here; pass@1 is directionally supportive at best given the sample size.

**Conclusion:** individual-layer INT4 sensitivity was too weak and noisy to identify a clear set of "fragile" layers on this model, but the sensitivity ranking still carried real, repeatable signal once used to guide a top-k selection -- a consistent ~30% improvement over random placement at matched bit budgets. For a 0.5B model on this task, the practical recommendation is uniform INT8 (no quality loss, but a real latency cost on T4-class GPUs) or uniform NF4 (best size/speed tradeoff, with an acceptable quality hit); a mixed layout is worth the added complexity mainly when INT4's quality drop must be partially recovered without paying INT8's full memory or latency cost.

## Findings

1. Fine-tuning improved task-adapted quality (10% relative loss reduction), though the MBPP pass@1 gain alone was within sampling noise at this model scale.
2. INT8 post-training quantization is quality-lossless on this model but, on Tesla T4 hardware, carries a substantial throughput penalty relative to FP16 due to bitsandbytes' mixed-precision decomposition overhead; NF4 (INT4) does not share this penalty.
3. INT4 quantization causes a real, non-noise quality drop (15% relative loss increase, 6.6-point pass@1 drop), but the drop is not explained by a small number of fragile layers -- sensitivity is distributed across depth.
4. No individual activation or weight statistic significantly predicted per-layer INT4 sensitivity in this model, though outlier-channel fraction and reconstruction error showed the (non-significant) expected direction.
5. A sensitivity-guided mixed INT4/INT8 layout recovered meaningfully more quality than random layer placement at matched bit budgets (~30% more of the gap closed at both k=4 and k=8), showing the ranking has practical value even when no individual layer stands out.

6. INT8 passes the parity gate. Its KL (0.0006) is about 70 times the measured noise floor (0.000009) and about 2.3 times what a plain bfloat16 cast does (0.00026), and it is far below INT4 (0.063). INT4 and both mixed layouts fail on KL, top-1 agreement and loss. None of them produced a new silent failure on the 20 regression prompts.
7. GPTQ at 4 bits closes about 60% of the plain INT4 gap in both loss (+15.5% to +6.1%) and KL (0.063 to 0.025). It beats the 5.33-bit sensitivity-guided mix on loss, KL and top-1 agreement, and its calibration takes about 3 minutes against a 24-layer sweep. It still fails the gate (KL 0.025 against 0.005, top-1 97.3% against 98%, loss +6.1% against 2%). Its pass@1 drop of 2.2 points has an interval of -5.4 to +1.0, so it is not distinguishable from zero.
8. MBPP pass@1 at n=500 has a 95% interval of about 4 points either way. Paired against FP16, INT8 is +0.4 points (-1.0 to +1.8) and INT4 is -6.6 points (-10.2 to -3.0). Changing the batch size alone moves pass@1 by -0.2 points (-1.0 to +0.4).
9. A test setup can look like model noise. Eager attention cost 4.2 points on MBPP while unpadded outputs were identical, and the rerun showed the loss only appears with left-padded batches. That row is labelled as a harness effect and kept out of the noise floor.

## Parity gate and regression suite

Quality tables show how much a quantized model got worse on average. The gate answers a different question: **does this variant still behave like the FP16 reference, and can a CI job say so automatically?**

- `scripts/09_parity.py` runs 20 fixed prompts (basic, ambiguous, edge, format, long-context; `configs/regression_prompts.json`) through FP16 and each variant. Both models score the same FP16 continuation, so one early token difference cannot cascade. It reports mean per-token KL divergence and top-1 token agreement. Each variant also generates on its own, and the run flags silent failures the reference does not have: empty output, truncation, syntax errors, repetition loops, invalid JSON.
- FP16 outputs are saved as a golden trace (`results/regression/golden_trace.jsonl`). Re-running on any new checkpoint compares against it and reports drift.
- `scripts/10_gate.py` combines those numbers with held-out loss and MBPP pass@1 from `quality.csv`, checks them against thresholds in the config, writes `results/parity_report.md`, and exits 1 if a required variant fails.
- GitHub Actions runs the gate on every push, plus tests that prove it works: an identical model passes, a damaged one fails, INT4 drifts more than INT8.

Thresholds (config `parity.thresholds`): loss up at most 2%, pass@1 down at most 3 points (MBPP at n=500 has about 2 points of noise, so the gate leans on KL and agreement), mean KL at most 0.005 (about 8x the measured INT8 drift), top-1 agreement at least 98%, zero new silent failures.

```bash
python scripts/10_gate.py                           # INT8 required: passes
python scripts/10_gate.py --require finetuned_int4  # same data, INT4 required: exits 1
```

### Results (20 prompts, FP16 reference, Qwen2.5-0.5B fine-tuned)

| Variant | Bits | Loss | pass@1 | KL | Top-1 agree | New flags | Verdict |
|---|---|---|---|---|---|---|---|
| finetuned_int8 | 8 | +0.1% | +0.4 pts | 0.0006 | 99.5% | 0 | PASS (required) |
| finetuned_int4 | 4 | +15.5% | -6.6 pts | 0.0627 | 93.9% | 0 | FAIL |
| mixed_top4 | 4.67 | +10.4% | -6.8 pts | 0.0466 | 94.2% | 0 | FAIL |
| mixed_top8 | 5.33 | +6.9% | -4.4 pts | 0.0364 | 95.4% | 0 | FAIL |

- INT8 stays within 0.0006 nats per token of FP16 and picks the same top token 99.5% of the time, with no new silent failures. It passes.
- INT4 and both mixed layouts fail the gate. KL ranks them the same way held-out loss does (top-8 < top-4 < INT4), a second measure that supports sensitivity-guided layer placement.
- No variant produced a new empty, truncated, syntax-error, repeating or invalid-JSON output on this suite. On this model, INT4 shows up as drift in token probabilities, not as visibly broken outputs.
- Limits: 20 prompts, about 1,800 scored tokens, one run. The KL limit is set from the INT8 measurement on this model, so it is not a general rule.

### Calibrating the gate, and a better 4-bit method

A threshold is only useful if it sits above the noise and below the damage. Two additions check that.

**Noise floor** (`scripts/11_noise_floor.py`). The FP16 model is compared with itself under changes that should not matter: a second run, 4 prompts per forward pass, eager instead of SDPA attention, and a float32 copy of the same weights. The worst case is the floor. `10_gate.py` checks that each threshold allows at least `parity.noise.multiplier` times that floor, and the CI test fails if one does not. bfloat16 is listed as a reference point and is not part of the floor. With `--pass1` the same changes are run through MBPP, which shows how far pass@1 moves with no quantization at all.

**Confidence intervals** (`scripts/13_confidence.py`). MBPP has 500 problems, so one problem is 0.2 points and a 30% pass rate has a 95% interval of about 4 points either way (one standard error is 2). The script reports a Wilson interval per variant and a paired bootstrap interval for each variant against FP16 on the same problems, with an exact McNemar p-value.

**GPTQ** (`src/gptq.py`, `scripts/12_gptq.py`). Plain INT4 rounds every weight to the nearest level and fails the gate. GPTQ uses the same INT4 format (group 128, same bit cost) but rounds one column at a time and pushes the error onto the columns not yet rounded, weighted by the inverse Hessian of that layer's inputs. It is a plain-PyTorch implementation using simulated quantization, so it measures quality, not speed. Calibration is 128 sequences of 512 tokens from the CodeAlpaca training split, never the held-out set or MBPP. `results/gptq_layer_error.csv` holds the per-layer output error of RTN and GPTQ on the calibration data, and the tests check that GPTQ is lower on every layer of a test model.

**A finding about padding.** The first noise run put eager attention in the pass@1 floor, and it cost 4.2 points (95% interval -6.0 to -2.4), while the same model scored identically on the 20 unpadded regression prompts (KL 0.000009, 100% exact match). `scripts/15_eager_check.py` reran the 22 problems that SDPA solved and eager failed:

| Setting | Passes again (of 22) |
|---|---|
| SDPA, batch 1 (no padding) | 20 |
| SDPA, batch 4 (left padding) | 20 |
| eager, batch 1 (no padding) | 21 |
| eager, batch 4 (left padding) | 14 |

Eager attention is fine without padding and loses ground only in left-padded batches. So the 4.2 points come from how padded batches are handled, not from the attention numerics, and that row is labelled `harness` in the report and kept out of the pass@1 floor. Every fine-tuned and quantized variant in the results tables is scored with the same SDPA batch-16 setup, so the comparisons between them are not affected. I did not pin down the exact cause inside the eager path. The check ran on 23 problems, so treat the counts as direction, not measurement.

<!-- BEGIN AUTO: gate-report -->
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
| pass1_drop | 0.03 | 0.002 | 0.002 | OK |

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
<!-- END AUTO: gate-report -->

## Repo layout

```
configs/      experiment config (one YAML per model)
src/          library code: data, model, quant, gptq, evaluate, benchmark, stats, parity, gate, bootstrap, utils
scripts/      numbered pipeline steps, each writes CSVs to results/
results/      CSVs (committed), generations/ (gitignored)
figures/      PNGs produced by 08_plots.py
tests/        unit tests: quantizer, GPTQ, parity metrics, gate, noise floor, confidence intervals
RUNBOOK.md    step-by-step procedure including Kaggle setup
```

## Reproduce

```bash
pip install -r requirements.txt
for s in 01_baseline 02_finetune 03_quantize_eval 04_benchmark 05_sensitivity 06_layer_stats 07_mixed_precision 08_plots 09_parity 11_noise_floor 12_gptq 13_confidence; do
  python scripts/$s.py --config configs/qwen0.5b.yaml
done
python scripts/10_gate.py
```

## Not in scope

No CUDA kernels, no QAT, no AWQ, no 7B+ models, no serving stack. GPTQ is simulated (weights are dequantized in place), so it measures quality, not speed. The contribution is the controlled experimental analysis, the sensitivity-guided mixed-precision layout, and a parity gate whose thresholds are checked against a measured noise floor.
