"""Pass/fail logic for the parity gate.

No torch import here on purpose: CI can run the gate on the committed CSVs
with only pyyaml installed.

A variant is compared to the FP16 reference on:
  loss_rel_increase  held-out loss, relative increase       (quality.csv)
  pass1_drop         MBPP pass@1 drop, absolute             (quality.csv)
  kl_mean            mean per-token KL(FP16 || candidate)   (parity.csv)
  top1_agreement     share of positions with same top token (parity.csv)
  new_flags          silent failures FP16 does not have     (parity.csv)
"""
import csv
from pathlib import Path

REFERENCE = "finetuned_fp16"
SKIP = {"base_fp16", REFERENCE}

# metric, threshold key, comparison
CHECKS = [
    ("loss_rel_increase", "max_loss_rel_increase", "<="),
    ("pass1_drop", "max_pass1_drop", "<="),
    ("kl_mean", "max_kl_mean", "<="),
    ("top1_agreement", "min_top1_agreement", ">="),
    ("new_flags", "max_new_flags", "<="),
]


def read_csv(path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def build_metrics(quality_rows: list[dict], parity_rows: list[dict]) -> dict[str, dict]:
    q = {r["variant"]: r for r in quality_rows}
    p = {r["variant"]: r for r in parity_rows}
    if REFERENCE not in q:
        raise ValueError(f"{REFERENCE} row missing from quality.csv")
    ref_loss = float(q[REFERENCE]["heldout_loss"])
    ref_p1 = float(q[REFERENCE]["mbpp_pass1"])
    out = {}
    for name, r in q.items():
        if name in SKIP:
            continue
        m = {
            "loss_rel_increase": (float(r["heldout_loss"]) - ref_loss) / ref_loss,
            "pass1_drop": ref_p1 - float(r["mbpp_pass1"]),
            "avg_weight_bits": float(r["avg_weight_bits"]),
        }
        for key in ("kl_mean", "top1_agreement", "new_flags"):
            val = (p.get(name) or {}).get(key, "")
            if val not in ("", None):
                m[key] = float(val)
        out[name] = m
    return out


def evaluate(metrics: dict, thresholds: dict, strict: bool = False) -> dict:
    """Returns {"passed": bool, "checks": [{metric, value, limit, op, status}]}.
    status is pass / fail / n/a. A missing metric is n/a, and fails only when strict."""
    checks, passed = [], True
    for metric, key, op in CHECKS:
        if key not in thresholds:
            continue
        limit = thresholds[key]
        value = metrics.get(metric)
        if value is None:
            status = "fail" if strict else "n/a"
        elif op == "<=":
            status = "pass" if value <= limit else "fail"
        else:
            status = "pass" if value >= limit else "fail"
        if status == "fail":
            passed = False
        checks.append({"metric": metric, "value": value, "limit": limit, "op": op, "status": status})
    return {"passed": passed, "checks": checks}


def _fmt(metric: str, value) -> str:
    if value is None:
        return "-"
    if metric == "loss_rel_increase":
        return f"{100 * value:+.1f}%"
    if metric == "pass1_drop":
        return f"{-100 * value:+.1f} pts"
    if metric == "top1_agreement":
        return f"{100 * value:.1f}%"
    if metric == "kl_mean":
        return f"{value:.4f}"
    if metric == "new_flags":
        return f"{int(value)}"
    return str(value)


def render_report(results: dict[str, dict], required: list[str]) -> str:
    """results: variant -> {"metrics": {...}, "verdict": {...}}. Markdown table."""
    head = ["Variant", "Bits", "Loss", "pass@1", "KL", "Top-1 agree", "New flags", "Verdict"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, res in results.items():
        m, v = res["metrics"], res["verdict"]
        ok = "PASS" if v["passed"] else "FAIL"
        tag = " (required)" if name in required else ""
        lines.append("| " + " | ".join([
            name, f"{m['avg_weight_bits']:g}",
            _fmt("loss_rel_increase", m.get("loss_rel_increase")),
            _fmt("pass1_drop", m.get("pass1_drop")),
            _fmt("kl_mean", m.get("kl_mean")),
            _fmt("top1_agreement", m.get("top1_agreement")),
            _fmt("new_flags", m.get("new_flags")),
            ok + tag,
        ]) + " |")
    return "\n".join(lines)


def run_gate(cfg_path: str, results_dir: str, require: list[str] | None = None,
             strict: bool | None = None) -> tuple[int, str, dict]:
    """Returns (exit_code, markdown_report, per-variant results). Exit 1 if a required variant fails."""
    import yaml
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)
    pc = cfg["parity"]
    required = require if require is not None else pc.get("required", [])
    strict = pc.get("strict", False) if strict is None else strict
    metrics = build_metrics(read_csv(Path(results_dir) / "quality.csv"),
                            read_csv(Path(results_dir) / "parity.csv"))
    unknown = [v for v in required if v not in metrics]
    if unknown:
        raise ValueError(f"required variants not found in results: {unknown}")
    results = {}
    for name in dict.fromkeys(list(pc.get("variants", list(metrics))) + list(required)):
        if name not in metrics:
            continue
        results[name] = {"metrics": metrics[name],
                         "verdict": evaluate(metrics[name], pc["thresholds"], strict)}
    code = 1 if any(not results[v]["verdict"]["passed"] for v in required if v in results) else 0
    return code, render_report(results, required), results
