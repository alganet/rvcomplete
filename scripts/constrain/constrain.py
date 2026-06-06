#!/usr/bin/env python3
"""Constrained-decoding backbone (shared by eval; mirrored by the browser demo).

Validity is enforced HERE, not learned: every suggestion is ranked from the
canonical suggestion vocabulary (data/symbols/suggest_vocab.json), filtered by
cursor position (`::` builder vs `->` chain) and by the characters already typed.
With this layer on, hallucination is ~0 by construction and the fine-tune's only
job is RANKING — which is exactly what we measure.

Two entry points:
  rank_completions(...) -> ranked list of valid rule names (top-k). Exact:
    a cheap first-token logit prefilter selects candidates, then each is
    teacher-force scored by mean token log-prob. This is the product behavior.
  generate_free(...) -> the raw model's unconstrained completion (one identifier),
    used to measure the bare model's hallucination/validity for comparison.
"""
from __future__ import annotations

import json
import re
import os

_ID = re.compile(r"\s*([A-Za-z_]\w*)")


class Vocab:
    """Allowed suggestion names per cursor position, with typed-prefix filtering."""

    def __init__(self, path: str):
        v = json.load(open(path))
        self.builder = sorted(set(v["builder"]))
        self.chain = sorted(set(v["chain"]))
        self._b = set(self.builder)
        self._c = set(self.chain)
        self._first_tok = {}   # (op, typed) -> {name: first_remainder_token_id}
        self._tok_ids = {}     # (op, typed, name) -> [remainder token ids]

    def names(self, op: str):
        return self.builder if op == "::" else self.chain

    def is_valid(self, op: str, name: str) -> bool:
        return name in (self._b if op == "::" else self._c)

    def candidates(self, op: str, typed: str):
        names = self.names(op)
        if typed:
            return [n for n in names if n.startswith(typed)]
        return names

    def first_token_ids(self, op, typed, tok):
        """Cache name -> first token id of its remainder (after `typed`). Built once."""
        key = (op, typed)
        if key in self._first_tok:
            return self._first_tok[key]
        ft, ids = {}, {}
        for n in self.candidates(op, typed):
            rem = n[len(typed):] if typed and n.startswith(typed) else n
            t = tok(rem, add_special_tokens=False)["input_ids"] if rem else []
            ids[n] = t
            ft[n] = t[0] if t else -1
        self._first_tok[key] = ft
        self._tok_ids[key] = ids
        return ft


def op_before_cursor(prefix: str) -> str:
    """Which vocabulary applies at the cursor: '::' (builder) or '->' (chain)."""
    p = prefix.rstrip()
    # The cursor sits right after the last `::` or `->` (possibly with typed chars
    # already after it). Strip a trailing partial identifier first.
    m = re.search(r"(::|->)\s*[A-Za-z_]\w*$", p)
    if m:
        return m.group(1)
    if p.endswith("::"):
        return "::"
    if p.endswith("->"):
        return "->"
    # Fall back to the nearest operator in the tail.
    last_cc = p.rfind("::")
    last_arrow = p.rfind("->")
    return "::" if last_cc >= last_arrow else "->"


def typed_prefix(prefix: str) -> str:
    """The partial rule identifier already typed after the last operator (type-ahead)."""
    m = re.search(r"(?:::|->)\s*([A-Za-z_]\w*)$", prefix.rstrip())
    return m.group(1) if m else ""


def default_vocab_path() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(here, "..", "..", "data", "symbols", "suggest_vocab.json")


def rank_completions(model, tok, prefix, suffix, fim, vocab: Vocab,
                     op=None, typed=None, k=5, prefilter=12, device="cuda"):
    """Return up to k valid rule names ranked by the model, constrained to vocab.

    fim = (begin, hole, end) sentinels. The FIM prompt already contains `typed`
    inside `prefix`, so candidates are scored on the REMAINING suffix of the name.
    """
    import torch

    if op is None:
        op = op_before_cursor(prefix)
    if typed is None:
        typed = typed_prefix(prefix)
    cands = vocab.candidates(op, typed)
    if not cands:
        return []

    fim_b, fim_s, fim_m = fim
    prompt = f"{fim_b}{prefix}{fim_s}{suffix}{fim_m}"
    base_ids = tok(prompt, return_tensors="pt").to(device)

    # --- one prompt forward: gives first-token logits AND a reusable KV cache.
    with torch.no_grad():
        out = model(**base_ids, use_cache=True)
    next_logits = out.logits[0, -1, :].float()
    next_logsm = torch.log_softmax(next_logits, dim=-1)
    past = out.past_key_values

    first_tok = vocab.first_token_ids(op, typed, tok)
    tok_ids = vocab._tok_ids[(op, typed)]

    # --- cheap prefilter: rank candidates by their first remainder token's logit
    #     (cached; no per-candidate tokenization). Fully-typed names rank top.
    scored = []
    for name in cands:
        ft = first_tok.get(name, -1)
        scored.append((name, float("inf") if ft < 0 else next_logits[ft].item()))
    scored.sort(key=lambda x: x[1], reverse=True)
    shortlist = [n for n, _ in scored[: max(k, prefilter)]]

    # --- exact: mean token log-prob of each shortlisted remainder, reusing the
    #     prompt KV so each candidate only forwards its 1-3 remainder tokens.
    results = []
    for name in shortlist:
        ids = tok_ids.get(name) or []
        if not ids:
            results.append((name, 0.0))   # already fully typed
            continue
        lp = next_logsm[ids[0]].item()    # first token scored from prompt logits
        if len(ids) > 1:
            feed = torch.tensor([ids[:-1]], device=device)
            with torch.no_grad():
                o = model(input_ids=feed, past_key_values=past, use_cache=True)
            ls = torch.log_softmax(o.logits[0].float(), dim=-1)
            for i in range(len(ids) - 1):
                lp += ls[i, ids[i + 1]].item()
        results.append((name, lp / len(ids)))
    results.sort(key=lambda x: x[1], reverse=True)
    return [n for n, _ in results[:k]]


def generate_free(model, tok, prefix, suffix, fim, max_new_tokens=12, device="cuda"):
    """Unconstrained greedy completion -> leading identifier (raw model behavior)."""
    import torch
    fim_b, fim_s, fim_m = fim
    prompt = f"{fim_b}{prefix}{fim_s}{suffix}{fim_m}"
    ids = tok(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        g = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                            pad_token_id=tok.eos_token_id)
    raw = tok.decode(g[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
    m = _ID.match(raw)
    return (m.group(1) if m else ""), raw
