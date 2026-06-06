#!/usr/bin/env python3
"""Assemble the final training/eval dataset from all FIM shards.

Merges data/fim/*.jsonl (real + verified-synthetic + provider-mined), dedups by
the exact FIM `text`, and partitions by the per-example `split` field. Any text
that appears as `eval` anywhere is forced into eval and removed from train, so
there is no train/eval leakage (the eval set stays purely held-out real
test-suite completions, per Section 4.4).

Pure stdlib — runs under any Python.

Balance note: `combined` is now a BREADTH-only shard (combine_chains.php `single`
tier — every validator seen once at a node; the un-affine `pairs` tier is retired).
The RANKING signal comes from `idiomatic` (the affinity-driven scalar/scalar2/scalar3
tiers) + `real`. So do NOT force 50/50 idiomatic:combined — let idiomatic dominate.
Cap an origin only to bound total size or stop one shard from swamping the rest; the
per-validator coverage floor is enforced separately by scripts/coverage/track_coverage.php.

Usage:
  python scripts/train/assemble_dataset.py [--fim-dir data/fim] [--out data/dataset]
  # optional, only if a shard grows unwieldy:  --cap idiomatic=120000
"""
import argparse
import glob
import json
import os
from collections import Counter


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fim-dir", default="data/fim")
    ap.add_argument("--out", default="data/dataset")
    ap.add_argument("--cap", action="append", default=[],
                    help="origin=N: deterministically (stride-)downsample TRAIN examples of "
                         "this origin to N, to bound size or stop one shard swamping the rest. "
                         "Repeatable. Prefer letting idiomatic dominate (it carries ranking).")
    args = ap.parse_args()
    caps = {}
    for c in args.cap:
        k, _, v = c.partition("=")
        caps[k] = int(v)

    shards = sorted(glob.glob(os.path.join(args.fim_dir, "*.jsonl")))
    if not shards:
        raise SystemExit(f"no FIM shards in {args.fim_dir}")

    # text -> record; track whether any occurrence is eval.
    records: dict[str, dict] = {}
    is_eval: set[str] = set()
    origins: Counter = Counter()
    for shard in shards:
        with open(shard) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                text = rec["text"]
                if rec.get("split") == "eval":
                    is_eval.add(text)
                records.setdefault(text, rec)
                origins[rec.get("origin", "?")] += 1

    # Partition unique records into eval (forced) and train (the rest).
    train_recs = [(t, r) for t, r in records.items() if t not in is_eval]
    eval_recs = [(t, r) for t, r in records.items() if t in is_eval]

    # Deterministic per-origin caps on TRAIN (50/50 balance). Stride-sample so the
    # kept subset spans the whole origin (not just a prefix), reproducibly.
    if caps:
        by_origin: dict[str, list] = {}
        for item in train_recs:
            by_origin.setdefault(item[1].get("origin", "?"), []).append(item)
        kept = []
        for origin, items in by_origin.items():
            cap = caps.get(origin)
            if cap is not None and len(items) > cap:
                stride = len(items) / cap
                items = [items[int(i * stride)] for i in range(cap)]
            kept.extend(items)
        train_recs = kept

    os.makedirs(args.out, exist_ok=True)
    train_path = os.path.join(args.out, "train.jsonl")
    eval_path = os.path.join(args.out, "eval.jsonl")
    train_origins: Counter = Counter()

    def row_of(text, rec):
        return {
            "text": text, "prefix": rec.get("prefix"), "suffix": rec.get("suffix"),
            "middle": rec.get("middle"), "kind": rec.get("kind"),
            "base": rec.get("base"), "origin": rec.get("origin"),
        }

    with open(train_path, "w") as tf:
        for text, rec in train_recs:
            tf.write(json.dumps(row_of(text, rec), ensure_ascii=False) + "\n")
            train_origins[rec.get("origin", "?")] += 1
    with open(eval_path, "w") as ef:
        for text, rec in eval_recs:
            ef.write(json.dumps(row_of(text, rec), ensure_ascii=False) + "\n")

    print(f"shards merged: {len(shards)}")
    print(f"raw examples (pre-dedup): {sum(origins.values())}  by origin: {dict(origins)}")
    print(f"unique examples: {len(records)}")
    print(f"  train: {len(train_recs)} -> {train_path}  by origin: {dict(train_origins)}")
    print(f"  eval:  {len(eval_recs)} -> {eval_path}")


if __name__ == "__main__":
    main()
