#!/usr/bin/env python3
"""Dataset ranking-bias + FIM-middle coverage diagnostic (read-only).

The fine-tune's only job is RANKING (validity is free via constrained decoding),
so the training distribution IS the model's prior. This script measures two things
that a confusion-matrix-style eval can't, straight off the FIM examples:

  1. CONTEXT -> NEXT-RULE distribution. For a leading context (the validator right
     before the cursor, e.g. `stringVal` in `v::stringVal()->`), what does the
     corpus teach as the next node, and how often? This is where the non-idiomatic
     bias lives: if `greaterThan`/`not`/`nullOr` show up after a string type, the
     model will rank them. We flag a watch-list of rules that should NOT follow
     string contexts.

  2. FIM-MIDDLE coverage. Per validator, how many examples place it in INTERIOR
     position (a real right-neighbor follows: suffix continues with `->`/`::`)
     versus APPEND position (end of chain). Validators that only ever appear at the
     end get no mid-chain-edit training — the gap §3b targets.

Usage:
  python scripts/eval/context_distribution.py [files...] [--contexts a,b,c] [--top 12]
  # defaults to data/dataset/train.jsonl
"""
import argparse
import json
import os
import re
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

# Non-idiomatic `->` continuations, split by where they're wrong:
#   WRAPPERS belong as openers (v::not(v::...)) and are never a continuation,
#     in ANY context -> always a red flag.
#   COMPARISONS are ASCII-legal but meaningless after a STRING type (idiomatic
#     after numeric) -> a red flag only in string contexts.
WRAPPERS = ["not", "nullOr", "undefOr"]
COMPARISONS = ["greaterThan", "lessThan", "greaterThanOrEqual", "lessThanOrEqual"]
_WRAP = set(WRAPPERS)


def watch_for(ctx: str) -> list:
    """Watch-list applicable to a leading context (comparisons only for strings)."""
    return WRAPPERS + (COMPARISONS if ctx.lower().startswith("string") else [])

# Last `::name(` / `->name(` call in the prefix = the leading context at the cursor.
_LEAD = re.compile(r"(?:::|->)\s*([A-Za-z_]\w*)\s*\(")
# A right-neighbor follows when the suffix continues the chain past this node.
_INTERIOR = re.compile(r"(^\s*(?:->|::))|(\)\s*(?:->|::))")


def leading_context(prefix: str) -> str:
    """The validator immediately before the cursor, or '(opener)' for bare v::."""
    m = _LEAD.findall(prefix)
    return m[-1] if m else "(opener)"


def is_interior(suffix: str) -> bool:
    """True when a real right-neighbor follows (mid-chain insert), not chain-end."""
    return bool(_INTERIOR.search(suffix or ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*",
                    default=[os.path.join(ROOT, "data", "dataset", "train.jsonl")])
    ap.add_argument("--contexts", default="stringVal,stringType,intType,numericVal",
                    help="comma-separated leading contexts to report next-rule dists for")
    ap.add_argument("--top", type=int, default=12)
    args = ap.parse_args()

    contexts = [c for c in args.contexts.split(",") if c]
    # context -> Counter(next_rule); validator -> {interior, append}
    nextrule = defaultdict(Counter)
    fim_interior = Counter()
    fim_append = Counter()
    wrap_continuation = Counter()   # base in WRAPPERS at a `->` cursor (the LEAK — want 0)
    wrap_opener = Counter()         # base in WRAPPERS at a `::`/arg cursor (legit openers)
    n = 0

    for path in args.files:
        if not os.path.isfile(path):
            print(f"!! missing: {path}")
            continue
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                n += 1
                base = r.get("base") or ""
                prefix = r.get("prefix", "")
                ctx = leading_context(prefix)
                if base:
                    nextrule[ctx][base] += 1
                    if is_interior(r.get("suffix", "")):
                        fim_interior[base] += 1
                    else:
                        fim_append[base] += 1
                    # wrapper position: a `->` cursor (prefix ends with `->`) is a
                    # continuation (the leak); anything else (`::`, `(`, `, v::`) is an opener.
                    if base in _WRAP:
                        if prefix.rstrip().endswith("->"):
                            wrap_continuation[base] += 1
                        else:
                            wrap_opener[base] += 1

    print(f"\n=== ranking-bias + FIM-middle diagnostic ===")
    print(f"files: {', '.join(os.path.relpath(f, ROOT) for f in args.files)}")
    print(f"examples: {n}\n")

    # ---- 1. context -> next-rule distributions ----------------------------
    print("--- next-rule distribution per leading context ---")
    for ctx in contexts:
        dist = nextrule.get(ctx)
        if not dist:
            print(f"\n[{ctx}]  (no examples)")
            continue
        total = sum(dist.values())
        watch = watch_for(ctx)
        print(f"\n[{ctx}]  total={total}")
        for name, c in dist.most_common(args.top):
            flag = "  <-- WATCH" if name in watch else ""
            print(f"    {name:24} {c:6}  {100*c/total:5.1f}%{flag}")
        # explicit watch-list rollup for this context
        watch_hits = {w: dist[w] for w in watch if dist.get(w)}
        if watch_hits:
            tot_w = sum(watch_hits.values())
            print(f"    watch-list total: {tot_w} ({100*tot_w/total:.1f}%) -> {watch_hits}")
        else:
            print(f"    watch-list total: 0 (clean)")

    # ---- 2. FIM-middle coverage -------------------------------------------
    all_rules = set(fim_interior) | set(fim_append)
    interior_only = sorted(r for r in all_rules if fim_interior[r] and not fim_append[r])
    append_only = sorted(r for r in all_rules if fim_append[r] and not fim_interior[r])
    both = sorted(r for r in all_rules if fim_interior[r] and fim_append[r])
    tot_int = sum(fim_interior.values())
    tot_app = sum(fim_append.values())

    print("\n--- FIM-middle (interior) coverage ---")
    print(f"examples: interior(insert)={tot_int}  append(end)={tot_app}  "
          f"({100*tot_int/(tot_int+tot_app):.1f}% interior)" if (tot_int+tot_app) else "")
    print(f"validators: {len(both)} have BOTH, {len(append_only)} APPEND-ONLY "
          f"(no mid-chain training), {len(interior_only)} interior-only")
    if append_only:
        print(f"  append-only (need interior coverage): {', '.join(append_only)}")

    # ---- 3. wrapper position (not/nullOr/undefOr) -------------------------
    # Wrappers are OPENERS. Any `->` continuation is the leak that surfaces bare
    # not()/nullOr() in chain ranking. Want wrap_continuation == 0; openers are fine.
    print("\n--- wrapper position (not/nullOr/undefOr) ---")
    leak = sum(wrap_continuation.values())
    opn = sum(wrap_opener.values())
    print(f"openers (after ::/(/key): {opn}  -> {dict(wrap_opener)}")
    if leak:
        print(f"  !! `->`-CONTINUATION LEAK: {leak}  -> {dict(wrap_continuation)}  (want 0)")
    else:
        print(f"  `->`-continuation leak: 0 (clean — wrappers never follow `->`)")


if __name__ == "__main__":
    main()
