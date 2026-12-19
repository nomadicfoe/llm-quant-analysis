"""GPTQ 4-bit quantization (Frantar et al., 2022) in plain PyTorch.

Same INT4 format as the round-to-nearest baseline in quant.py (asymmetric, group 128),
so the bit cost is identical. The only thing that changes is HOW each weight is rounded:

  RTN   rounds every weight on its own to the nearest level.
  GPTQ  rounds one column at a time and pushes the rounding error onto the columns not yet
        rounded, weighted by the inverse Hessian H = E[x x^T] of that layer's inputs.
        The goal is to keep the layer OUTPUT close, not the weights.

Needs calibration data. Here: CodeAlpaca training text, never the held-out set and never MBPP.

Like the rest of the project this is simulated: weights are quantized then dequantized in
place, so the model still runs in FP16 and the rounding error is exactly what a real
4-bit kernel would see.
"""
import torch

from .model import decoder_layers, linear_modules
from .quant import fake_quant_int4


class _StopForward(Exception):
    """Raised from a hook to stop the forward pass once a block's inputs are collected."""


def _params(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale and zero-point per output row for one group of columns. Same rule as fake_quant_int4."""
    mn = w.amin(dim=1, keepdim=True)
    mx = w.amax(dim=1, keepdim=True)
    scale = ((mx - mn) / 15.0).clamp(min=1e-8)
    zero = torch.round(-mn / scale)
    return scale, zero


def _qdq(w: torch.Tensor, scale: torch.Tensor, zero: torch.Tensor) -> torch.Tensor:
    q = torch.clamp(torch.round(w / scale) + zero, 0, 15)
    return (q - zero) * scale


@torch.no_grad()
def gptq_quantize_weight(w: torch.Tensor, H: torch.Tensor, group: int = 128,
                         percdamp: float = 0.01) -> torch.Tensor:
    """w: [out, in] weight. H: [in, in] sum or mean of x x^T over calibration tokens.
    Returns the fake-quantized weight, same shape and dtype as w."""
    W = w.detach().float().clone()
    out_f, in_f = W.shape
    H = H.detach().float().clone()

    dead = torch.diagonal(H) == 0          # input channel never active in calibration
    idx = torch.arange(in_f, device=W.device)
    H[idx[dead], idx[dead]] = 1.0
    W[:, dead] = 0.0

    base = torch.diagonal(H).mean()
    for attempt in range(6):               # raise the damping if H is not positive definite
        Hd = H.clone()
        Hd.diagonal().add_(percdamp * (10 ** attempt) * base)
        try:
            L = torch.linalg.cholesky(Hd)
            break
        except RuntimeError:
            if attempt == 5:
                raise
    Hinv = torch.linalg.cholesky(torch.cholesky_inverse(L), upper=True)

    Q = torch.zeros_like(W)
    for i1 in range(0, in_f, group):
        i2 = min(i1 + group, in_f)
        scale, zero = _params(W[:, i1:i2])   # from weights already corrected by earlier groups
        W1 = W[:, i1:i2].clone()
        Err = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        for i in range(i2 - i1):
            col = W1[:, i]
            d = Hinv1[i, i]
            q = _qdq(col.unsqueeze(1), scale, zero).squeeze(1)
            Q[:, i1 + i] = q
            err = (col - q) / d
            W1[:, i:] -= err.unsqueeze(1) * Hinv1[i, i:].unsqueeze(0)
            Err[:, i] = err
        W[:, i2:] -= Err @ Hinv[i1:i2, i2:]
    return Q.to(w.dtype)


@torch.no_grad()
def output_error(w: torch.Tensor, q: torch.Tensor, H_mean: torch.Tensor) -> float:
    """Relative layer-output error E||(w - q) x||^2 / E||w x||^2 on the calibration inputs.
    H_mean is the MEAN of x x^T. This is the quantity GPTQ minimizes."""
    w, q = w.float(), q.float()
    d = w - q
    num = ((d @ H_mean) * d).sum()
    den = ((w @ H_mean) * w).sum().clamp(min=1e-12)
    return (num / den).item()


def calibration_batches(tok, texts: list[str], seq_len: int, n_seq: int,
                        batch_size: int, device) -> list[torch.Tensor]:
    """Concatenate the texts into one token stream and cut fixed-length segments (no padding)."""
    stream: list[int] = []
    for t in texts:
        stream.extend(tok(t, add_special_tokens=False).input_ids + [tok.eos_token_id])
        if len(stream) >= seq_len * n_seq:
            break
    if len(stream) < seq_len * n_seq:
        raise ValueError(f"only {len(stream)} calibration tokens, need {seq_len * n_seq}. "
                         "Pass more texts or lower n_seq.")
    ids = torch.tensor(stream[: seq_len * n_seq]).view(n_seq, seq_len)
    return [ids[i:i + batch_size].to(device) for i in range(0, n_seq, batch_size)]


@torch.no_grad()
def quantize_model_gptq(model, batches: list[torch.Tensor], group: int = 128,
                        percdamp: float = 0.01, log=None) -> tuple[dict, list[dict]]:
    """Sequential GPTQ over every decoder block, in place.

    Block i sees inputs that already passed through the quantized blocks 0..i-1, as in the
    paper. Returns (originals, rows). originals plugs into quant.restore(). rows holds, per
    Linear, the output error of RTN and of GPTQ on the calibration data.
    """
    layers = decoder_layers(model)
    originals: dict = {}
    rows: list[dict] = []
    dev = next(model.parameters()).device

    for idx, layer in enumerate(layers):
        lins = linear_modules(layer)
        H = {n: torch.zeros(m.in_features, m.in_features, device=dev, dtype=torch.float32)
             for n, m in lins.items()}
        count = {n: 0 for n in lins}

        def make_hook(name):
            def hook(_mod, args):
                x = args[0].detach().reshape(-1, args[0].shape[-1]).float()
                H[name].addmm_(x.t(), x)
                count[name] += x.shape[0]
            return hook

        def stop(_mod, _args, _out):
            raise _StopForward

        handles = [m.register_forward_pre_hook(make_hook(n)) for n, m in lins.items()]
        handles.append(layer.register_forward_hook(stop))
        try:
            for b in batches:
                try:
                    model(input_ids=b, use_cache=False)
                except _StopForward:
                    pass
        finally:
            for h in handles:
                h.remove()

        for name, lin in lins.items():
            Hm = H[name] / max(1, count[name])
            w = lin.weight.data
            rtn = fake_quant_int4(w, group)
            q = gptq_quantize_weight(w, Hm, group, percdamp)
            rows.append({"layer": idx, "module": name,
                         "rtn_err": round(output_error(w, rtn, Hm), 6),
                         "gptq_err": round(output_error(w, q, Hm), 6)})
            originals[(idx, name)] = w.clone()
            lin.weight.data.copy_(q)
        del H
        if log:
            r = [x for x in rows if x["layer"] == idx]
            log.info("block %2d  mean output error  RTN %.5f  GPTQ %.5f", idx,
                     sum(x["rtn_err"] for x in r) / len(r), sum(x["gptq_err"] for x in r) / len(r))
    return originals, rows
