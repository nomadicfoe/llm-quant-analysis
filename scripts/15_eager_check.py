"""Step 15: why does eager attention lower MBPP pass@1 when unpadded parity is identical?

Reruns only the problems where FP16/SDPA and FP16/eager disagree (taken from the committed
results/pass1_per_problem.csv), under four settings: SDPA or eager, batch 1 (no padding) or
batch 4 (left padding). Prints how many of each disagreement group pass again.
"""
import csv
import gc
import json

import torch

from _common import setup
from src.data import load_mbpp
from src.evaluate import mbpp_pass_at_1
from src.model import load_finetuned, load_tokenizer

cfg, log = setup("15_eager_check")
res = cfg["paths"]["results_dir"]
table = {r["task_id"]: r for r in csv.DictReader(open(f"{res}/pass1_per_problem.csv"))}
d1 = [t for t, r in table.items() if r["finetuned_fp16"] == "1" and r["fp16_eager"] == "0"]
d2 = [t for t, r in table.items() if r["finetuned_fp16"] == "0" and r["fp16_eager"] == "1"]
log.info("disagreements: %d only SDPA passed, %d only eager passed", len(d1), len(d2))
if not d1 and not d2:
    raise SystemExit("no disagreements, nothing to check")

wanted = set(d1 + d2)
probs = [p for p in load_mbpp(cfg) if str(p["task_id"]) in wanted]
tok = load_tokenizer(cfg, cfg["paths"]["merged_dir"])


def passed(path):
    return {str(json.loads(l)["task_id"]): bool(json.loads(l)["passed"]) for l in open(path)}


rows = []
for attn in ("sdpa", "eager"):
    model = load_finetuned(cfg, attn_implementation=attn)
    for bs in (1, 4):
        c = {**cfg, "eval": {**cfg["eval"], "batch_size": bs}}
        path = f"{res}/generations/check_{attn}_bs{bs}.jsonl"
        mbpp_pass_at_1(model, tok, probs, c, save_to=path)
        got = passed(path)
        row = {"attn": attn, "batch": bs,
               "only_sdpa_set": f"{sum(got[t] for t in d1)}/{len(d1)}",
               "only_eager_set": f"{sum(got[t] for t in d2)}/{len(d2)}"}
        rows.append(row)
        log.info("%s", row)
    del model
    gc.collect()
    torch.cuda.empty_cache()

with open(f"{res}/eager_check.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("\nonly_sdpa_set  = problems SDPA(bs16) passed and eager(bs4) failed: how many pass now")
print("only_eager_set = problems SDPA(bs16) failed and eager(bs4) passed: how many pass now")
