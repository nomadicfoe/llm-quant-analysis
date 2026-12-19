"""Step 12: GPTQ 4-bit on the fine-tuned model, through the same gate as every other variant.

Plain INT4 (round-to-nearest) fails the gate. This asks whether a calibrated method with
the SAME bit cost (INT4, group 128) fixes it. Calibration text is CodeAlpaca training data only.

Writes:
  results/quality.csv      row finetuned_gptq4 (held-out loss, MBPP pass@1)
  results/parity.csv       row finetuned_gptq4 (KL, top-1 agreement, flags vs FP16)
  results/gptq_layer_error.csv   per-Linear output error, RTN vs GPTQ, on calibration data
  results/regression/outputs_finetuned_gptq4.jsonl
Resumable at the row level: a row already in a CSV is not written twice.
"""
import csv
import json
import os

from _common import setup
from src.data import load_codealpaca, load_mbpp
from src.evaluate import heldout_loss, mbpp_pass_at_1
from src.gptq import calibration_batches, quantize_model_gptq
from src.model import load_finetuned, load_tokenizer
from src.parity import build_reference, evaluate_candidate, load_prompts
from src.utils import append_csv, device, done_values

VARIANT = "finetuned_gptq4"
cfg, log = setup("12_gptq")
smoke = cfg.get("_smoke", False)
gc_, pc = cfg["gptq"], cfg["parity"]
res_dir = cfg["paths"]["results_dir"]
suffix = "_smoke" if smoke else ""
q_csv, p_csv = f"{res_dir}/quality.csv", f"{res_dir}/parity{suffix}.csv"
have_q = VARIANT in done_values(q_csv, "variant")
have_p = VARIANT in done_values(p_csv, "variant")
if not smoke and have_q and have_p:
    raise SystemExit(f"{VARIANT} is already in quality.csv and parity.csv. Nothing to do.")

tok = load_tokenizer(cfg, cfg["paths"]["merged_dir"])
model = load_finetuned(cfg)
train, heldout = load_codealpaca(cfg)
items = load_prompts(pc["prompts_file"])
max_new = pc["max_new_tokens"]
n_seq = gc_["n_calib_seqs"]
if smoke:
    items, max_new, n_seq = items[:5], 16, 16

log.info("FP16 reference on %d prompts", len(items))
refs = build_reference(model, tok, items, max_new)

texts = [ex["prompt"] + ex["response"] for ex in train]
batches = calibration_batches(tok, texts, gc_["calib_seq_len"], n_seq,
                              gc_["calib_batch_size"], device())
log.info("GPTQ: %d calibration sequences x %d tokens, group %d",
         n_seq, gc_["calib_seq_len"], cfg["quant"]["int4_group_size"])
originals, rows = quantize_model_gptq(model, batches, cfg["quant"]["int4_group_size"],
                                      gc_["percdamp"], log)
better = sum(r["gptq_err"] < r["rtn_err"] for r in rows)
log.info("GPTQ output error below RTN on %d of %d Linear layers", better, len(rows))

err_path = f"{res_dir}/gptq_layer_error{suffix}.csv"
with open(err_path, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["layer", "module", "rtn_err", "gptq_err"])
    w.writeheader()
    w.writerows(rows)

row, records = evaluate_candidate(model, tok, items, refs, max_new)
log.info("%s  KL %.5f  top1 %.4f  exact %.2f  new flags %d", VARIANT, row["kl_mean"],
         row["top1_agreement"], row["exact_match_rate"], row["new_flags"])
if not have_p:
    append_csv(p_csv, {"variant": VARIANT, **row})
    reg_dir = f"{res_dir}/regression{suffix}"
    os.makedirs(reg_dir, exist_ok=True)
    with open(f"{reg_dir}/outputs_{VARIANT}.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in records)

loss = heldout_loss(model, tok, heldout[:64] if smoke else heldout, cfg)
log.info("%s  held-out loss %.4f", VARIANT, loss)
if smoke:
    print("smoke run done. Nothing written to quality.csv.")
    raise SystemExit(0)

if not have_q:
    p1 = mbpp_pass_at_1(model, tok, load_mbpp(cfg), cfg,
                        save_to=f"{res_dir}/generations/{VARIANT}.jsonl")
    log.info("%s  pass@1 %.4f", VARIANT, p1)
    append_csv(q_csv, {"variant": VARIANT, "stage": "finetuned", "precision": "gptq4",
                       "heldout_loss": round(loss, 5), "mbpp_pass1": round(p1, 4),
                       "n_mbpp": cfg["data"]["n_mbpp"], "avg_weight_bits": 4.0})
print("Next: python scripts/10_gate.py")
