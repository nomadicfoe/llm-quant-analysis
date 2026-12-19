"""The parity metrics must be zero for an identical model and fire for a damaged one."""
import copy

import torch

from src.gate import evaluate
from src.parity import build_reference, evaluate_candidate, kl_and_agreement, output_flags
from src.quant import apply_precision, uniform

ITEMS = [
    {"id": "a", "category": "basic", "expect": "any",
     "prompt": "### Instruction : write a python function ### Response :"},
    {"id": "b", "category": "basic", "expect": "any",
     "prompt": "### Instruction : reverse string list ### Response :"},
]
THR = {"max_kl_mean": 0.02, "min_top1_agreement": 0.97, "max_new_flags": 0}


def test_identical_model_has_zero_drift(tiny_model, tok):
    refs = build_reference(tiny_model, tok, ITEMS, 12)
    row, _ = evaluate_candidate(tiny_model, tok, ITEMS, refs, 12)
    assert row["kl_mean"] < 1e-6
    assert row["top1_agreement"] == 1.0
    assert row["exact_match_rate"] == 1.0
    assert evaluate(row, THR)["passed"]


def test_damaged_model_fails_the_gate(tiny_model, tok):
    refs = build_reference(tiny_model, tok, ITEMS, 12)
    bad = copy.deepcopy(tiny_model)
    torch.manual_seed(1)
    with torch.no_grad():
        for p in bad.parameters():
            p.add_(torch.randn_like(p) * 0.5)
    row, _ = evaluate_candidate(bad, tok, ITEMS, refs, 12)
    assert row["kl_mean"] > THR["max_kl_mean"]
    verdict = evaluate(row, THR)
    assert not verdict["passed"]
    assert any(c["metric"] == "kl_mean" and c["status"] == "fail" for c in verdict["checks"])


def test_more_aggressive_quantization_drifts_more(tiny_model, tok):
    refs = build_reference(tiny_model, tok, ITEMS, 12)
    kl = {}
    for prec in ("int8", "int4"):
        m = copy.deepcopy(tiny_model)
        apply_precision(m, uniform(3, prec), 128)
        kl[prec] = evaluate_candidate(m, tok, ITEMS, refs, 12)[0]["kl_mean"]
    assert 0 < kl["int8"] < kl["int4"]


def test_kl_and_agreement_basic():
    lp = torch.log_softmax(torch.tensor([[2.0, 0.0, 0.0], [0.0, 2.0, 0.0]]), -1)
    k, a, n = kl_and_agreement(lp, lp)
    assert (k, a, n) == (0.0, 2.0, 2)
    flipped = lp[:, [1, 0, 2]]
    k, a, n = kl_and_agreement(lp, flipped)
    assert k > 0 and a == 0.0


def test_output_flags():
    assert output_flags("", "code", False) == ["empty"]
    assert output_flags("   \n### Instruction", "any", False) == ["empty"]
    assert output_flags("def f(:\n    pass", "code", False) == ["syntax_error"]
    assert output_flags("def f(x):\n    return x", "code", False) == []
    assert "truncated" in output_flags("def f(x):\n    ret", "code", True)
    assert "syntax_error" not in output_flags("def f(x):\n    ret", "code", True)
    assert output_flags('["list", "dict"]', "json", False) == []
    assert output_flags("lists and dicts", "json", False) == ["invalid_json"]
    assert "repetition" in output_flags("x = 1\nx = 1\nx = 1\nx = 1\nx = 1", "any", False)
