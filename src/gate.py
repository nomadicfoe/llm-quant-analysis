"""Pass/fail logic for the parity gate.

No torch import here on purpose: CI can run the gate on the committed CSVs
with only pyyaml installed.

A variant is compared to the FP16 reference on:
  loss_rel_increase  held-out loss, relative increase       (quality.csv)
  pass1_drop         MBPP pass@1 drop, absolute             (quality.csv)
  kl_mean            mean per-token KL(FP16 || candidate)   (parity.csv)
  top1_agreement     share of positions with same top token (parity.csv)
  new_flags          silent failures FP16 does not have     (parity.csv)

Two extra sections are added to the report when their CSVs exist:
  noise_floor.csv  how far the metrics move with NOTHING quantized. The thresholds must sit
                   above this by parity.noise.multiplier, or a healthy model could fail.
  pass1_ci.csv     95% intervals on MBPP pass@1, paired against FP16.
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


# ---------- noise floor and confidence sections ----------

def _num(v):
    return None if v in ("", None) else float(v)


def floor_summary(noise_rows: list[dict]) -> dict | None:
    """Worst case over the rows with kind == 'noise' (reference points like bf16 are excluded)."""
    rows = [r for r in noise_rows if r.get("kind") == "noise"]
    if not rows:
        return None
    kl = [_num(r.get("kl_mean")) for r in rows if _num(r.get("kl_mean")) is not None]
    t1 = [_num(r.get("top1_agreement")) for r in rows if _num(r.get("top1_agreement")) is not None]
    fl = [_num(r.get("new_flags")) for r in rows if _num(r.get("new_flags")) is not None]
    return {"kl": max(kl), "top1": min(t1), "new_flags": max(fl) if fl else 0.0, "n": len(rows)}


def calibration_checks(thresholds: dict, floor: dict | None, multiplier: float,
                       ci_rows: list[dict] | None = None) -> list[dict]:
    """Is each threshold far enough above the measured noise? Each item:
    {check, limit, floor, needed, ok}. 'needed' is the least the limit must allow."""
    out = []
    if floor is None:
        return out
    if "max_kl_mean" in thresholds:
        need = multiplier * floor["kl"]
        out.append({"check": "kl_mean", "limit": thresholds["max_kl_mean"], "floor": floor["kl"],
                    "needed": need, "ok": thresholds["max_kl_mean"] >= need})
    if "min_top1_agreement" in thresholds:
        allowed = 1 - thresholds["min_top1_agreement"]
        need = multiplier * (1 - floor["top1"])
        out.append({"check": "top1_disagreement", "limit": allowed, "floor": 1 - floor["top1"],
                    "needed": need, "ok": allowed >= need})
    if "max_new_flags" in thresholds:
        out.append({"check": "new_flags", "limit": thresholds["max_new_flags"],
                    "floor": floor["new_flags"], "needed": floor["new_flags"],
                    "ok": thresholds["max_new_flags"] >= floor["new_flags"]})
    noise_drops = [-_num(r["diff_vs_fp16"]) for r in (ci_rows or [])
                   if r.get("kind") == "noise" and _num(r.get("diff_vs_fp16")) is not None]
    if "max_pass1_drop" in thresholds and noise_drops:
        worst = max(0.0, max(noise_drops))
        out.append({"check": "pass1_drop", "limit": thresholds["max_pass1_drop"], "floor": worst,
                    "needed": worst, "ok": thresholds["max_pass1_drop"] >= worst})
    return out


def render_noise_section(noise_rows: list[dict], thresholds: dict, multiplier: float,
                         ci_rows: list[dict] | None = None) -> str:
    floor = floor_summary(noise_rows)
    if floor is None:
        return ""
    lines = ["### Noise floor (FP16 vs itself, nothing quantized)", "",
             "| Change | Kind | KL | Top-1 agree | Exact match | New flags |", "|---|---|---|---|---|---|"]
    for r in noise_rows:
        t1, ex, nf = _num(r.get("top1_agreement")), _num(r.get("exact_match_rate")), _num(r.get("new_flags"))
        lines.append("| " + " | ".join([
            r["variant"], r.get("kind", ""), f"{float(r['kl_mean']):.6f}",
            "-" if t1 is None else f"{100 * t1:.2f}%",
            "-" if ex is None else f"{100 * ex:.0f}%",
            "-" if nf is None else f"{int(nf)}"]) + " |")
    lines += ["", f"Floor = worst case over the `noise` rows: KL {floor['kl']:.6f}, "
              f"top-1 {100 * floor['top1']:.2f}%, new flags {int(floor['new_flags'])}. "
              f"Thresholds must allow at least {multiplier:g}x that.", ""]
    checks = calibration_checks(thresholds, floor, multiplier, ci_rows)
    lines += ["| Threshold | Limit | Noise floor | Needed | Status |", "|---|---|---|---|---|"]
    for c in checks:
        lines.append(f"| {c['check']} | {c['limit']:.6g} | {c['floor']:.6g} | {c['needed']:.6g} | "
                     f"{'OK' if c['ok'] else 'TOO TIGHT'} |")
    return "\n".join(lines)


def render_ci_section(ci_rows: list[dict]) -> str:
    if not ci_rows:
        return ""
    lines = ["### MBPP pass@1 with 95% intervals", "",
             "| Variant | Kind | pass@1 | 95% interval | vs FP16 (paired) | McNemar p |",
             "|---|---|---|---|---|---|"]
    for r in ci_rows:
        d = _num(r.get("diff_vs_fp16"))
        if d is None:
            diff, p = "-", "-"
        else:
            diff = f"{100 * d:+.1f} pts [{100 * float(r['diff_lo']):+.1f}, {100 * float(r['diff_hi']):+.1f}]"
            p = f"{float(r['mcnemar_p']):.3f}"
        lines.append("| " + " | ".join([
            r["variant"], r.get("kind", ""), f"{100 * float(r['pass1']):.1f}%",
            f"{100 * float(r['wilson_lo']):.1f} to {100 * float(r['wilson_hi']):.1f}", diff, p]) + " |")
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

    report = render_report(results, required)
    nc = pc.get("noise", {})
    multiplier = nc.get("multiplier", 3)
    noise_rows = read_csv(Path(results_dir) / "noise_floor.csv")
    ci_rows = read_csv(Path(results_dir) / "pass1_ci.csv")
    section = render_noise_section(noise_rows, pc["thresholds"], multiplier, ci_rows)
    if section:
        report += "\n\n" + section
        floor = floor_summary(noise_rows)
        bad = [c["check"] for c in calibration_checks(pc["thresholds"], floor, multiplier, ci_rows)
               if not c["ok"]]
        if bad and nc.get("enforce", False):
            code = 1
            report += f"\n\nCalibration FAILED (enforced): thresholds too tight for {', '.join(bad)}."
    ci = render_ci_section(ci_rows)
    if ci:
        report += "\n\n" + ci
    return code, report, results
