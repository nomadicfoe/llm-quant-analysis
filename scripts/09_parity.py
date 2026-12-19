"""Step 9: output parity of each quantized variant against the FP16 reference.

Runs the fixed regression prompts (configs/regression_prompts.json) through the
FP16 model, then through each candidate. Writes:
  results/parity.csv                      one row per variant (KL, agreement, flags)
  results/regression/golden_trace.jsonl   FP16 reference outputs, committed; every later
                                          run compares FP16 against it to catch drift
  results/regression/outputs_<variant>.jsonl   per-prompt outputs and flags
Resumable: variants already in parity.csv are skipped (--force to redo).
"""
import json

from _common import setup
from src.model import load_finetuned, load_tokenizer
from src.parity import build_reference, evaluate_candidate, golden_drift, load_prompts
from src.quant import apply_precision, mixed, restore, uniform
from src.utils import append_csv, done_values, read_csv


def extra(ap):
    ap.add_argument("--force", action="store_true", help="redo variants already in parity.csv")
    ap.add_argument("--update-golden", action="store_true",
                    help="overwrite the golden trace with this run's FP16 outputs")


cfg, log = setup("09_parity", extra)
args = cfg["_args"]
pc = cfg["parity"]
res_dir = cfg["paths"]["results_dir"]
suffix = "_smoke" if cfg.get("_smoke") else ""
out_csv = f"{res_dir}/parity{suffix}.csv"
reg_dir = f"{res_dir}/regression{suffix}"
golden_path = f"{res_dir}/regression/golden_trace.jsonl"
import os
os.makedirs(reg_dir, exist_ok=True)

items = load_prompts(pc["prompts_file"])
max_new = pc["max_new_tokens"]
if cfg.get("_smoke"):
    items, max_new = items[:5], 16

tok = load_tokenizer(cfg, cfg["paths"]["merged_dir"])
model = load_finetuned(cfg)
n_layers, group = cfg["model"]["n_layers"], cfg["quant"]["int4_group_size"]
quality = {r["variant"]: r for r in read_csv(f"{res_dir}/quality.csv")}

log.info("building FP16 reference on %d prompts", len(items))
refs = build_reference(model, tok, items, max_new)
ref_rows = [{"id": r["id"], "category": r["category"], "text": r["text"],
             "flags": r["flags"], "hit_limit": r["hit_limit"]} for r in refs]

done = set() if args["force"] else done_values(out_csv, "variant")
drift = golden_drift(refs, golden_path)
if drift is not None:
    log.info("FP16 vs golden trace: %.1f%% of prompts identical", 100 * drift)
if not cfg.get("_smoke"):
    if drift is None or args["update_golden"]:
        os.makedirs(os.path.dirname(golden_path), exist_ok=True)
        with open(golden_path, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in ref_rows)
        log.info("wrote golden trace to %s", golden_path)
if "finetuned_fp16" not in done:
    append_csv(out_csv, {"variant": "finetuned_fp16", "n_prompts": len(items),
                         "golden_exact_match": "" if drift is None else round(drift, 4),
                         "ref_flags": sum(len(r["flags"]) for r in refs)})
with open(f"{reg_dir}/outputs_finetuned_fp16.jsonl", "w") as f:
    f.writelines(json.dumps(r) + "\n" for r in ref_rows)


def plan_for(name: str) -> dict:
    if name.endswith("_int8"):
        return uniform(n_layers, "int8")
    if name.endswith("_int4"):
        return uniform(n_layers, "int4")
    layers = [int(x) for x in quality[name]["int8_layers"].split()]
    return mixed(n_layers, layers)


for name in pc["variants"]:
    if name in done:
        log.info("skip %s (done)", name)
        continue
    orig = apply_precision(model, plan_for(name), group)
    row, records = evaluate_candidate(model, tok, items, refs, max_new)
    restore(model, orig)
    log.info("%-16s KL %.5f  top1 %.3f  exact %.2f  new flags %d",
             name, row["kl_mean"], row["top1_agreement"], row["exact_match_rate"], row["new_flags"])
    with open(f"{reg_dir}/outputs_{name}.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)
    append_csv(out_csv, {"variant": name, **row})
