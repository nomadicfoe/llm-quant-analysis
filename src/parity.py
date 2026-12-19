"""Output parity between a quantized model and its FP16 reference.

For each regression prompt:
  1. The FP16 reference greedy-generates a continuation (the "golden" output).
  2. Reference and candidate both score that same continuation (teacher forcing),
     so one early token difference cannot cascade into the later positions.
       kl_mean         mean per-token KL(reference || candidate), in nats
       top1_agreement  share of positions where both pick the same top token
  3. The candidate also greedy-generates on its own.
       exact_match / prefix_match_frac   how far its text follows the reference
       new_flags       silent failures (empty, truncated, bad syntax, repetition,
                       bad JSON) that the candidate has and the reference does not
"""
import ast
import json
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import StoppingCriteriaList

from .data import format_prompt
from .evaluate import StopOnMarker, extract_code


def load_prompts(path: str) -> list[dict]:
    items = json.loads(Path(path).read_text())
    for it in items:
        inp = ""
        if "input_template" in it:
            inp = "".join(it["input_template"].format(i=i) for i in range(1, it["input_count"] + 1))
        elif it.get("input"):
            inp = it["input"]
        it["prompt"] = format_prompt(it["instruction"], inp)
    return items


# ---------- silent degradation checks ----------

def _repeats(text: str) -> bool:
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    run = 1
    for a, b in zip(lines, lines[1:]):
        run = run + 1 if a == b else 1
        if run >= 4:
            return True
    words = text.split()
    n = 8
    grams = Counter(tuple(words[i:i + n]) for i in range(max(0, len(words) - n + 1)))
    return bool(grams) and max(grams.values()) >= 3


def _valid_json(text: str) -> bool:
    for open_c, close_c in (("[", "]"), ("{", "}")):
        a, b = text.find(open_c), text.rfind(close_c)
        if a != -1 and b > a:
            try:
                json.loads(text[a:b + 1])
                return True
            except ValueError:
                return False
    return False


def output_flags(text: str, expect: str, hit_limit: bool) -> list[str]:
    """Flags for one generation. expect is 'code', 'json' or 'any'."""
    body = text.split("###")[0].strip()
    if not body:
        return ["empty"]
    flags = []
    if hit_limit:
        flags.append("truncated")
    if expect == "code" and not hit_limit:
        try:
            ast.parse(extract_code(body))
        except (SyntaxError, ValueError):
            flags.append("syntax_error")
    if expect == "json" and not _valid_json(body):
        flags.append("invalid_json")
    if _repeats(body):
        flags.append("repetition")
    return flags


# ---------- generation and scoring ----------

@torch.no_grad()
def greedy(model, tok, prompt: str, max_new_tokens: int) -> dict:
    enc = tok(prompt, return_tensors="pt").to(model.device)
    plen = enc["input_ids"].shape[1]
    out = model.generate(
        **enc, max_new_tokens=max_new_tokens, do_sample=False,
        pad_token_id=tok.pad_token_id,
        stopping_criteria=StoppingCriteriaList([StopOnMarker(tok, plen)]))
    ids = out[0, plen:].tolist()
    hit_eos = tok.eos_token_id in ids
    if hit_eos:
        ids = ids[:ids.index(tok.eos_token_id)]
    text = tok.decode(ids, skip_special_tokens=True)
    hit_limit = len(out[0]) - plen >= max_new_tokens and not hit_eos and "###" not in text
    return {"prompt_ids": enc["input_ids"][0].tolist(), "gen_ids": ids,
            "text": text, "hit_limit": hit_limit}


@torch.no_grad()
def teacher_logprobs(model, prompt_ids: list[int], gen_ids: list[int]) -> torch.Tensor:
    """Log-probs [len(gen_ids), vocab] the model assigns at each generated position."""
    if not gen_ids:
        return torch.zeros(0, 1)
    ids = torch.tensor([prompt_ids + gen_ids], device=model.device)
    logits = model(input_ids=ids).logits[0].float()
    p = len(prompt_ids)
    return F.log_softmax(logits[p - 1:p - 1 + len(gen_ids)], dim=-1).cpu()


@torch.no_grad()
def teacher_logprobs_batched(model, refs: list[dict], batch_size: int, pad_id: int) -> list[torch.Tensor]:
    """Same numbers as teacher_logprobs, but several prompts per forward pass (right-padded).
    Used by the noise-floor test: batch composition changes the GPU kernels, not the model."""
    out = []
    for i in range(0, len(refs), batch_size):
        chunk = refs[i:i + batch_size]
        seqs = [r["prompt_ids"] + r["gen_ids"] for r in chunk]
        width = max(len(x) for x in seqs)
        ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), width), dtype=torch.long)
        for j, x in enumerate(seqs):
            ids[j, :len(x)] = torch.tensor(x)
            mask[j, :len(x)] = 1
        hidden = model.model(input_ids=ids.to(model.device),
                             attention_mask=mask.to(model.device)).last_hidden_state
        for j, r in enumerate(chunk):
            p, n = len(r["prompt_ids"]), len(r["gen_ids"])
            if n == 0:
                out.append(torch.zeros(0, 1))
                continue
            logits = model.lm_head(hidden[j, p - 1:p - 1 + n]).float()
            out.append(F.log_softmax(logits, dim=-1).cpu())
    return out


def summarize_teacher_forced(refs: list[dict], cand_lps: list[torch.Tensor]) -> dict:
    """KL and top-1 agreement only (no generation) from precomputed candidate log-probs."""
    kl_sum = agree = n_tok = 0
    for ref, lp in zip(refs, cand_lps):
        k, a, n = kl_and_agreement(ref["lp"], lp)
        kl_sum, agree, n_tok = kl_sum + k, agree + a, n_tok + n
    return {"n_prompts": len(refs), "n_tokens": n_tok,
            "kl_mean": round(kl_sum / max(1, n_tok), 6),
            "top1_agreement": round(agree / max(1, n_tok), 5)}


def build_reference(model, tok, items: list[dict], max_new_tokens: int) -> list[dict]:
    refs = []
    for it in items:
        g = greedy(model, tok, it["prompt"], max_new_tokens)
        g["lp"] = teacher_logprobs(model, g["prompt_ids"], g["gen_ids"])
        g["flags"] = output_flags(g["text"], it["expect"], g["hit_limit"])
        g["id"], g["category"] = it["id"], it["category"]
        refs.append(g)
    return refs


def _common_prefix(a: list[int], b: list[int]) -> int:
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n


def kl_and_agreement(ref_lp: torch.Tensor, cand_lp: torch.Tensor) -> tuple[float, float, int]:
    """Returns (sum of per-token KL, number of agreeing positions, number of positions)."""
    n = ref_lp.shape[0]
    if n == 0:
        return 0.0, 0.0, 0
    kl = (ref_lp.exp() * (ref_lp - cand_lp)).sum(-1).clamp(min=0)
    agree = (ref_lp.argmax(-1) == cand_lp.argmax(-1)).float().sum().item()
    return kl.sum().item(), agree, n


def evaluate_candidate(model, tok, items: list[dict], refs: list[dict],
                       max_new_tokens: int) -> tuple[dict, list[dict]]:
    """Returns (summary row, per-prompt records)."""
    kl_sum = agree_sum = n_tok = 0
    exact = new_flags = ref_flags = 0
    prefix_fracs, records = [], []
    for it, ref in zip(items, refs):
        cand_lp = teacher_logprobs(model, ref["prompt_ids"], ref["gen_ids"])
        k, a, n = kl_and_agreement(ref["lp"], cand_lp)
        kl_sum, agree_sum, n_tok = kl_sum + k, agree_sum + a, n_tok + n

        g = greedy(model, tok, it["prompt"], max_new_tokens)
        flags = output_flags(g["text"], it["expect"], g["hit_limit"])
        fresh = sorted(set(flags) - set(ref["flags"]))
        new_flags += len(fresh)
        ref_flags += len(ref["flags"])
        same = g["gen_ids"] == ref["gen_ids"]
        exact += same
        frac = _common_prefix(g["gen_ids"], ref["gen_ids"]) / max(1, len(ref["gen_ids"]))
        prefix_fracs.append(frac)
        records.append({"id": it["id"], "category": it["category"], "text": g["text"],
                        "flags": flags, "new_flags": fresh, "exact_match": same,
                        "prefix_match_frac": round(frac, 3),
                        "kl_mean": round(k / n, 5) if n else 0.0})
    row = {
        "n_prompts": len(items), "n_tokens": n_tok,
        "kl_mean": round(kl_sum / max(1, n_tok), 6),
        "top1_agreement": round(agree_sum / max(1, n_tok), 5),
        "exact_match_rate": round(exact / len(items), 4),
        "prefix_match_frac": round(sum(prefix_fracs) / len(items), 4),
        "new_flags": new_flags, "ref_flags": ref_flags,
    }
    return row, records


def golden_drift(refs: list[dict], golden_path: str) -> float | None:
    """Share of prompts whose FP16 output text equals the committed golden trace.
    None if there is no golden trace yet."""
    path = Path(golden_path)
    if not path.exists():
        return None
    golden = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        golden[r["id"]] = r["text"]
    common = [r for r in refs if r["id"] in golden]
    if not common:
        return None
    return sum(r["text"] == golden[r["id"]] for r in common) / len(common)
