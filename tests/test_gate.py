"""Gate logic and exit codes. The last test runs the real gate on the committed results."""
from pathlib import Path

import pytest
import yaml

from src.gate import build_metrics, evaluate, run_gate

ROOT = Path(__file__).resolve().parents[1]
THR = {"max_loss_rel_increase": 0.02, "max_pass1_drop": 0.03, "max_kl_mean": 0.02,
       "min_top1_agreement": 0.97, "max_new_flags": 0}


def q(variant, loss, p1, bits=8.0):
    return {"variant": variant, "heldout_loss": loss, "mbpp_pass1": p1, "avg_weight_bits": bits}


QUALITY = [q("base_fp16", 0.6, 0.27, 16), q("finetuned_fp16", 0.5, 0.30, 16),
           q("finetuned_int8", 0.501, 0.302), q("finetuned_int4", 0.58, 0.23, 4)]


def test_build_metrics_skips_reference_rows():
    m = build_metrics(QUALITY, [])
    assert set(m) == {"finetuned_int8", "finetuned_int4"}
    assert m["finetuned_int4"]["loss_rel_increase"] == pytest.approx(0.16)
    assert m["finetuned_int4"]["pass1_drop"] == pytest.approx(0.07)


def test_evaluate_pass_fail_and_na():
    m = build_metrics(QUALITY, [])
    assert evaluate(m["finetuned_int8"], THR)["passed"]
    assert not evaluate(m["finetuned_int4"], THR)["passed"]
    checks = {c["metric"]: c["status"] for c in evaluate(m["finetuned_int8"], THR)["checks"]}
    assert checks["kl_mean"] == "n/a"
    assert not evaluate(m["finetuned_int8"], THR, strict=True)["passed"]


def test_parity_metrics_can_fail_a_variant_that_passes_on_loss():
    parity = [{"variant": "finetuned_int8", "kl_mean": "0.09", "top1_agreement": "0.90", "new_flags": "2"}]
    m = build_metrics(QUALITY, parity)
    v = evaluate(m["finetuned_int8"], THR)
    assert not v["passed"]
    assert {c["metric"] for c in v["checks"] if c["status"] == "fail"} == {
        "kl_mean", "top1_agreement", "new_flags"}


def _write(tmp_path, required):
    import csv
    cfg = {"parity": {"variants": ["finetuned_int8", "finetuned_int4"], "required": required,
                      "strict": False, "thresholds": THR}}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    with open(tmp_path / "quality.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(QUALITY[0]))
        w.writeheader()
        w.writerows(QUALITY)


def test_exit_code_is_1_when_a_required_variant_fails(tmp_path):
    _write(tmp_path, ["finetuned_int4"])
    code, report, _ = run_gate(str(tmp_path / "c.yaml"), str(tmp_path))
    assert code == 1 and "FAIL (required)" in report


def test_exit_code_is_0_when_only_optional_variants_fail(tmp_path):
    _write(tmp_path, ["finetuned_int8"])
    code, report, results = run_gate(str(tmp_path / "c.yaml"), str(tmp_path))
    assert code == 0
    assert not results["finetuned_int4"]["verdict"]["passed"]


def test_committed_results_meet_the_gate():
    code, report, results = run_gate(str(ROOT / "configs/qwen0.5b.yaml"), str(ROOT / "results"))
    assert code == 0, report
    assert results["finetuned_int8"]["verdict"]["passed"]
    assert not results["finetuned_int4"]["verdict"]["passed"]
