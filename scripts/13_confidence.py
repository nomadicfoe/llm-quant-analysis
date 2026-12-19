"""Step 13: confidence intervals for MBPP pass@1.

MBPP has 500 problems, so one problem is 0.2 points and a 30% pass rate carries about +-4
points of sampling error. This script puts numbers on that:
  - a Wilson 95% interval per variant
  - a PAIRED bootstrap interval for each variant vs finetuned_fp16 on the same problems,
    plus an exact McNemar p-value
  - the same paired comparison for the no-quantization noise variants (fp16_eager, fp16_bs8,
    made by 11_noise_floor.py --pass1), so you can see how far pass@1 moves from numerics alone

Per-problem results come from results/generations/<variant>.jsonl (written by the earlier
steps) and are cached in results/pass1_per_problem.csv, which IS committed, so CI can use it.

  python scripts/13_confidence.py                              # CPU, from cached files
  python scripts/13_confidence.py --rerun finetuned_fp16 finetuned_int8 finetuned_int4
                                                               # GPU: regenerate missing variants
Writes results/pass1_ci.csv and results/pass1_ci.md.
"""
import csv
import json
import os
from pathlib import Path

from _common import setup
from src.bootstrap import paired_diff, wilson_ci
from src.utils import read_csv

REF = "finetuned_fp16"


def extra(ap):
    ap.add_argument("--rerun", nargs="*", default=[],
                    help="variants to regenerate on the GPU (needs the checkpoint)")


cfg, log = setup("13_confidence", extra)
cc = cfg["confidence"]
res_dir = Path(cfg["paths"]["results_dir"])
per_path = res_dir / "pass1_per_problem.csv"
quality = {r["variant"]: r for r in read_csv(res_dir / "quality.csv")}
model_variants = [REF] + [v for v in cc["variants"] if v != REF]
noise_variants = cc["noise_variants"]
harness_variants = cc.get("harness_variants", [])
extra_variants = noise_variants + harness_variants

# ---- load cached per-problem table: task_id -> {variant: 0/1}
table: dict[str, dict[str, int]] = {}
for r in read_csv(per_path):
    table[r["task_id"]] = {k: int(v) for k, v in r.items() if k != "task_id" and v != ""}


def merge_generations(variant: str) -> bool:
    path = res_dir / "generations" / f"{variant}.jsonl"
    if not path.exists():
        return False
    for line in path.read_text().splitlines():
        g = json.loads(line)
        table.setdefault(str(g["task_id"]), {})[variant] = int(bool(g["passed"]))
    return True


def has(variant: str) -> bool:
    return bool(table) and all(variant in row for row in table.values())


# ---- optional GPU regeneration
if cfg["_args"]["rerun"]:
    from src.data import load_mbpp
    from src.evaluate import mbpp_pass_at_1
    from src.model import load_finetuned, load_tokenizer
    from src.quant import apply_precision, restore
    from src.variants import plan_for
    tok = load_tokenizer(cfg, cfg["paths"]["merged_dir"])
    model = load_finetuned(cfg)
    problems = load_mbpp(cfg)
    for v in cfg["_args"]["rerun"]:
        orig = {}
        if v != REF:
            orig = apply_precision(model, plan_for(v, cfg["model"]["n_layers"], quality),
                                   cfg["quant"]["int4_group_size"])
        p1 = mbpp_pass_at_1(model, tok, problems, cfg, save_to=f"{res_dir}/generations/{v}.jsonl")
        restore(model, orig)
        log.info("%s regenerated, pass@1 %.4f", v, p1)
        merge_generations(v)          # replace any older cached column

for v in model_variants + extra_variants:
    if not has(v):
        merge_generations(v)

present = [v for v in model_variants + extra_variants if has(v)]
if table:
    with open(per_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["task_id"] + present)
        w.writeheader()
        for tid in sorted(table, key=lambda x: int(x)):
            w.writerow({"task_id": tid, **{v: table[tid][v] for v in present}})

# ---- statistics
rows = []
ref_vec = [table[t][REF] for t in sorted(table, key=int)] if has(REF) else None
for v in model_variants + extra_variants:
    kind = "noise" if v in noise_variants else "harness" if v in harness_variants else "model"
    if has(v):
        vec = [table[t][v] for t in sorted(table, key=int)]
        n, k = len(vec), sum(vec)
        lo, hi = wilson_ci(k, n)
        row = {"variant": v, "kind": kind, "n": n, "passes": k, "pass1": round(k / n, 4),
               "wilson_lo": round(lo, 4), "wilson_hi": round(hi, 4)}
        if ref_vec is not None and v != REF:
            d = paired_diff(vec, ref_vec, cc["n_boot"], cfg["seed"])
            row.update({"diff_vs_fp16": round(d["diff"], 4), "diff_lo": round(d["lo"], 4),
                        "diff_hi": round(d["hi"], 4), "only_variant": d["only_a"],
                        "only_fp16": d["only_b"], "mcnemar_p": round(d["mcnemar_p"], 4)})
        rows.append(row)
    elif v in quality and kind == "model":
        n = int(quality[v]["n_mbpp"])
        k = round(float(quality[v]["mbpp_pass1"]) * n)
        lo, hi = wilson_ci(k, n)
        rows.append({"variant": v, "kind": kind, "n": n, "passes": k,
                     "pass1": round(k / n, 4), "wilson_lo": round(lo, 4), "wilson_hi": round(hi, 4)})
        log.info("%s: no per-problem file, Wilson interval only. Use --rerun %s for the paired test.", v, v)

fields = ["variant", "kind", "n", "passes", "pass1", "wilson_lo", "wilson_hi", "diff_vs_fp16",
          "diff_lo", "diff_hi", "only_variant", "only_fp16", "mcnemar_p"]
with open(res_dir / "pass1_ci.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows({k: r.get(k, "") for k in fields} for r in rows)

from src.gate import render_ci_section  # noqa: E402
md = render_ci_section(rows)
(res_dir / "pass1_ci.md").write_text(md + "\n")
print(md)
