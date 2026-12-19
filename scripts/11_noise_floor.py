"""Step 11: how much do the parity metrics move when NOTHING is wrong?

A gate threshold is only meaningful if it sits above this floor. Each variant below changes
how the FP16 model is computed, not what it computes:

  fp16_rerun    same model, second pass          (is the setup deterministic at all?)
  fp16_batched  4 prompts per forward pass       (different GPU kernels, scored with teacher forcing)
  fp16_eager    eager attention instead of SDPA  (different attention kernel)
  fp32_upcast   same weights in float32          (FP16's own rounding error)
  bf16          bfloat16                         (reference point only, NOT part of the floor)

Writes results/noise_floor.csv. scripts/10_gate.py reads it and checks that the thresholds
in the config sit at least `parity.noise.multiplier` times above the floor.

  python scripts/11_noise_floor.py            # about 5 minutes
  python scripts/11_noise_floor.py --pass1    # also MBPP pass@1 under eager attention and batch 8
                                              # (about 20 more minutes). Shows how much pass@1
                                              # moves with no quantization at all.
"""
import gc
import os

import torch

from _common import setup
from src.model import load_finetuned, load_tokenizer
from src.parity import (build_reference, evaluate_candidate, load_prompts,
                        summarize_teacher_forced, teacher_logprobs_batched)
from src.utils import append_csv, done_values


def extra(ap):
    ap.add_argument("--pass1", action="store_true",
                    help="also run MBPP for fp16_eager and fp16_bs8 (slow)")


cfg, log = setup("11_noise_floor", extra)
pc = cfg["parity"]
nc = pc["noise"]
res_dir = cfg["paths"]["results_dir"]
suffix = "_smoke" if cfg.get("_smoke") else ""
out_csv = f"{res_dir}/noise_floor{suffix}.csv"
done = done_values(out_csv, "variant")

items = load_prompts(pc["prompts_file"])
max_new = pc["max_new_tokens"]
if cfg.get("_smoke"):
    items, max_new = items[:5], 16

tok = load_tokenizer(cfg, cfg["paths"]["merged_dir"])
model = load_finetuned(cfg)
log.info("building FP16 reference on %d prompts", len(items))
refs = build_reference(model, tok, items, max_new)


def record(name, kind, row):
    log.info("%-14s [%s]  KL %.6f  top1 %.4f  exact %s  new flags %s", name, kind, row["kl_mean"],
             row["top1_agreement"], row.get("exact_match_rate", "-"), row.get("new_flags", "-"))
    append_csv(out_csv, {"variant": name, "kind": kind, **row})


def free(m):
    del m
    gc.collect()
    torch.cuda.empty_cache()


if "fp16_rerun" not in done:
    row, _ = evaluate_candidate(model, tok, items, refs, max_new)
    record("fp16_rerun", "noise", row)

if "fp16_batched" not in done:
    lps = teacher_logprobs_batched(model, refs, nc["batch_size"], tok.pad_token_id)
    record("fp16_batched", "noise", summarize_teacher_forced(refs, lps))

for name, kind, dtype, attn in [("fp16_eager", "noise", "float16", "eager"),
                                ("fp32_upcast", "noise", "float32", None),
                                ("bf16", "reference", "bfloat16", None)]:
    if name in done:
        continue
    cand = load_finetuned(cfg, dtype=dtype, attn_implementation=attn)
    row, _ = evaluate_candidate(cand, tok, items, refs, max_new)
    record(name, kind, row)
    free(cand)

# Optional MBPP runs. They are independent of the rows above, so --pass1 can be added on a rerun.
if cfg["_args"]["pass1"] and not cfg.get("_smoke"):
    from src.data import load_mbpp
    from src.evaluate import mbpp_pass_at_1
    problems = load_mbpp(cfg)
    path = f"{res_dir}/generations/fp16_eager.jsonl"
    if not os.path.exists(path):
        cand = load_finetuned(cfg, attn_implementation="eager")
        cfg4 = {**cfg, "eval": {**cfg["eval"], "batch_size": 4}}  # eager attention needs much more memory
        log.info("fp16_eager pass@1 %.4f", mbpp_pass_at_1(cand, tok, problems, cfg4, save_to=path))
        free(cand)
    path = f"{res_dir}/generations/fp16_bs8.jsonl"
    if not os.path.exists(path):
        cfg8 = {**cfg, "eval": {**cfg["eval"], "batch_size": 8}}
        log.info("fp16_bs8 pass@1 %.4f", mbpp_pass_at_1(model, tok, problems, cfg8, save_to=path))

from src.gate import calibration_checks, floor_summary  # noqa: E402
from src.utils import read_csv  # noqa: E402

print("\nNoise floor written to", out_csv)
floor = floor_summary(read_csv(out_csv))
if floor:
    print(f"floor: KL {floor['kl']:.6f}  top-1 {100 * floor['top1']:.2f}%  new flags {int(floor['new_flags'])}")
    for c in calibration_checks(pc["thresholds"], floor, nc["multiplier"]):
        print(f"  {c['check']:<18} limit {c['limit']:.6g}  needed {c['needed']:.6g}  "
              f"{'OK' if c['ok'] else 'TOO TIGHT'}")
print("Next: python scripts/10_gate.py   (full report)")
