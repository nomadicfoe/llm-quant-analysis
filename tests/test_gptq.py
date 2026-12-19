"""GPTQ must beat round-to-nearest at the same bit cost, and must plug into the parity gate."""
import copy

import pytest
import torch
import torch.nn.functional as F

from src.gptq import (calibration_batches, gptq_quantize_weight, output_error,
                      quantize_model_gptq)
from src.parity import build_reference, evaluate_candidate
from src.model import decoder_layers, linear_modules
from src.quant import fake_quant_int4, restore

ITEMS = [{"id": "a", "category": "basic", "expect": "any",
          "prompt": "### Instruction : write a python function ### Response :"},
         {"id": "b", "category": "basic", "expect": "any",
          "prompt": "### Instruction : reverse string list ### Response :"}]


def _correlated_layer(seed=0, out_f=128, in_f=256, n=3000):
    g = torch.Generator().manual_seed(seed)
    mix = torch.randn(in_f, in_f, generator=g) * 0.3 + torch.eye(in_f)
    x = torch.randn(n, in_f, generator=g) @ mix
    w = torch.randn(out_f, in_f, generator=g) * 0.05
    return w, x.t() @ x / n


def test_gptq_beats_rtn_on_layer_output_error():
    w, H = _correlated_layer()
    rtn = output_error(w, fake_quant_int4(w, 128), H)
    gptq = output_error(w, gptq_quantize_weight(w, H, 128), H)
    assert gptq < 0.75 * rtn


def test_gptq_keeps_the_int4_format():
    w, H = _correlated_layer(out_f=16, in_f=256)
    q = gptq_quantize_weight(w.half(), H, 128)
    assert q.shape == w.shape and q.dtype == torch.float16
    for row in q.float():
        for g in range(0, 256, 128):
            assert len(torch.unique(row[g:g + 128])) <= 16


def test_gptq_handles_partial_group_and_dead_channels():
    w, H = _correlated_layer(out_f=8, in_f=200, n=500)
    q = gptq_quantize_weight(w, H, 128)               # last group has 72 columns
    assert q.shape == w.shape and torch.isfinite(q).all()
    H[:, 7] = 0
    H[7, :] = 0                                        # input channel 7 never active
    assert torch.isfinite(gptq_quantize_weight(w, H, 128)).all()


def test_calibration_batches_shape_and_too_little_text(tok):
    texts = ["### Instruction : write a python function ### Response : def f ( x ) : return x"] * 50
    batches = calibration_batches(tok, texts, seq_len=16, n_seq=8, batch_size=4, device="cpu")
    assert len(batches) == 2 and batches[0].shape == (4, 16)
    with pytest.raises(ValueError):
        calibration_batches(tok, texts[:1], seq_len=16, n_seq=8, batch_size=4, device="cpu")


def _quantize_tiny(tiny_model, tok):
    torch.manual_seed(0)
    batches = [torch.randint(0, len(tok), (8, 64)) for _ in range(8)]
    m = copy.deepcopy(tiny_model)
    originals, rows = quantize_model_gptq(m, batches, group=32)
    return m, originals, rows


def test_model_level_gptq_lowers_error_on_every_linear(tiny_model, tok):
    _, _, rows = _quantize_tiny(tiny_model, tok)
    assert len(rows) == 3 * 7
    assert all(r["gptq_err"] < r["rtn_err"] for r in rows)


def test_restore_undoes_gptq(tiny_model, tok):
    m, originals, _ = _quantize_tiny(tiny_model, tok)
    assert not torch.equal(decoder_layers(m)[0].self_attn.q_proj.weight,
                           decoder_layers(tiny_model)[0].self_attn.q_proj.weight)
    restore(m, originals)
    for a, b in zip(m.parameters(), tiny_model.parameters()):
        assert torch.equal(a, b)


def test_gptq_drifts_less_than_rtn_through_the_parity_metrics(tiny_model, tok):
    refs = build_reference(tiny_model, tok, ITEMS, 12)
    rtn = copy.deepcopy(tiny_model)
    for layer in decoder_layers(rtn):
        for lin in linear_modules(layer).values():
            lin.weight.data.copy_(fake_quant_int4(lin.weight.data, 32))
    gptq, _, _ = _quantize_tiny(tiny_model, tok)
    kl_rtn = evaluate_candidate(rtn, tok, ITEMS, refs, 12)[0]["kl_mean"]
    kl_gptq = evaluate_candidate(gptq, tok, ITEMS, refs, 12)[0]["kl_mean"]
    assert 0 < kl_gptq < kl_rtn
