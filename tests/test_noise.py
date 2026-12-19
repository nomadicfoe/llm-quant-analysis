"""Noise-floor machinery: batched scoring must equal single scoring, and the calibration
checks must flag a threshold that sits inside the noise."""
import csv
from pathlib import Path

import pytest
import torch
import yaml

from src.gate import (calibration_checks, floor_summary, render_ci_section,
                      render_noise_section, run_gate)
from src.parity import (build_reference, summarize_teacher_forced, teacher_logprobs,
                        teacher_logprobs_batched)
from src.variants import EXTERNAL, plan_for

ROOT = Path(__file__).resolve().parents[1]
ITEMS = [{"id": str(i), "category": "basic", "expect": "any",
          "prompt": "### Instruction : " + " ".join(["write a python function"] * (i + 1)) + " ### Response :"}
         for i in range(5)]
THR = {"max_loss_rel_increase": 0.02, "max_pass1_drop": 0.03, "max_kl_mean": 0.005,
       "min_top1_agreement": 0.98, "max_new_flags": 0}

NOISE = [
    {"variant": "fp16_rerun", "kind": "noise", "kl_mean": "0", "top1_agreement": "1.0", "new_flags": "0"},
    {"variant": "fp32_upcast", "kind": "noise", "kl_mean": "0.0004", "top1_agreement": "0.997", "new_flags": "0"},
    {"variant": "bf16", "kind": "reference", "kl_mean": "0.03", "top1_agreement": "0.9", "new_flags": "2"},
]


def test_batched_scoring_matches_single_scoring(tiny_model, tok):
    refs = build_reference(tiny_model, tok, ITEMS, 10)
    batched = teacher_logprobs_batched(tiny_model, refs, 3, tok.pad_token_id)
    for r, lp in zip(refs, batched):
        single = teacher_logprobs(tiny_model, r["prompt_ids"], r["gen_ids"])
        assert lp.shape == single.shape
        assert torch.allclose(lp, single, atol=1e-4)
    s = summarize_teacher_forced(refs, batched)
    assert s["kl_mean"] < 1e-6 and s["top1_agreement"] == 1.0 and s["n_prompts"] == 5


def test_floor_ignores_reference_rows():
    f = floor_summary(NOISE)
    assert f["kl"] == pytest.approx(0.0004) and f["top1"] == pytest.approx(0.997)
    assert f["new_flags"] == 0 and f["n"] == 2
    assert floor_summary([NOISE[2]]) is None


def test_calibration_passes_when_thresholds_clear_the_floor():
    checks = calibration_checks(THR, floor_summary(NOISE), 3)
    assert all(c["ok"] for c in checks)


def test_calibration_flags_thresholds_inside_the_noise():
    tight = {**THR, "max_kl_mean": 0.001, "min_top1_agreement": 0.999}
    bad = {c["check"] for c in calibration_checks(tight, floor_summary(NOISE), 3) if not c["ok"]}
    assert bad == {"kl_mean", "top1_disagreement"}


def test_pass1_noise_sets_a_floor_for_the_pass1_threshold():
    ci = [{"variant": "fp16_eager", "kind": "noise", "diff_vs_fp16": "-0.04"}]
    c = {x["check"]: x for x in calibration_checks(THR, floor_summary(NOISE), 3, ci)}
    assert not c["pass1_drop"]["ok"]
    ci = [{"variant": "fp16_eager", "kind": "noise", "diff_vs_fp16": "0.01"}]
    c = {x["check"]: x for x in calibration_checks(THR, floor_summary(NOISE), 3, ci)}
    assert c["pass1_drop"]["ok"] and c["pass1_drop"]["floor"] == 0.0


def test_sections_render():
    md = render_noise_section(NOISE, THR, 3)
    assert "Noise floor" in md and "fp32_upcast" in md and "| kl_mean |" in md
    assert render_noise_section([], THR, 3) == ""
    ci = [{"variant": "finetuned_int4", "kind": "model", "pass1": "0.23", "wilson_lo": "0.19",
           "wilson_hi": "0.27", "diff_vs_fp16": "-0.066", "diff_lo": "-0.1", "diff_hi": "-0.03",
           "mcnemar_p": "0.001"}]
    out = render_ci_section(ci)
    assert "-6.6 pts [-10.0, -3.0]" in out and "0.001" in out


def _write(tmp_path, enforce, noise_rows):
    q = [{"variant": "finetuned_fp16", "heldout_loss": 0.5, "mbpp_pass1": 0.3, "avg_weight_bits": 16},
         {"variant": "finetuned_int8", "heldout_loss": 0.501, "mbpp_pass1": 0.3, "avg_weight_bits": 8}]
    p = [{"variant": "finetuned_int8", "kl_mean": 0.0006, "top1_agreement": 0.995, "new_flags": 0}]
    cfg = {"parity": {"variants": ["finetuned_int8"], "required": ["finetuned_int8"], "strict": True,
                      "noise": {"multiplier": 3, "enforce": enforce}, "thresholds": THR}}
    (tmp_path / "c.yaml").write_text(yaml.safe_dump(cfg))
    for name, rows in (("quality.csv", q), ("parity.csv", p), ("noise_floor.csv", noise_rows)):
        with open(tmp_path / name, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


def test_gate_appends_noise_section_and_can_enforce(tmp_path):
    loud = [{"variant": "fp16_eager", "kind": "noise", "kl_mean": "0.01",
             "top1_agreement": "0.99", "new_flags": "0"}]
    _write(tmp_path, False, loud)
    code, report, _ = run_gate(str(tmp_path / "c.yaml"), str(tmp_path))
    assert code == 0 and "TOO TIGHT" in report and "FAILED (enforced)" not in report
    _write(tmp_path, True, loud)
    code, report, _ = run_gate(str(tmp_path / "c.yaml"), str(tmp_path))
    assert code == 1 and "FAILED (enforced)" in report
    _write(tmp_path, True, NOISE[:2])
    assert run_gate(str(tmp_path / "c.yaml"), str(tmp_path))[0] == 0


def test_committed_noise_floor_sits_below_the_thresholds():
    path = ROOT / "results" / "noise_floor.csv"
    if not path.exists():
        pytest.skip("noise_floor.csv not produced yet (scripts/11_noise_floor.py)")
    cfg = yaml.safe_load((ROOT / "configs/qwen0.5b.yaml").read_text())["parity"]
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    ci_path = ROOT / "results" / "pass1_ci.csv"
    ci = list(csv.DictReader(open(ci_path, newline=""))) if ci_path.exists() else []
    bad = [c for c in calibration_checks(cfg["thresholds"], floor_summary(rows),
                                         cfg["noise"]["multiplier"], ci) if not c["ok"]]
    assert not bad, bad


def test_plan_for_and_external_variants():
    quality = {"mixed_top4": {"int8_layers": "1 2"}}
    assert set(plan_for("finetuned_int8", 3, quality).values()) == {"int8"}
    assert set(plan_for("finetuned_int4", 3, quality).values()) == {"int4"}
    assert plan_for("mixed_top4", 3, quality) == {0: "int4", 1: "int8", 2: "int8"}
    assert "finetuned_gptq4" in EXTERNAL


def test_harness_rows_do_not_set_the_pass1_floor():
    ci = [{"variant": "fp16_eager", "kind": "harness", "diff_vs_fp16": "-0.042"},
          {"variant": "fp16_bs8", "kind": "noise", "diff_vs_fp16": "-0.002"}]
    c = {x["check"]: x for x in calibration_checks(THR, floor_summary(NOISE), 3, ci)}
    assert c["pass1_drop"]["ok"] and c["pass1_drop"]["floor"] == pytest.approx(0.002)
