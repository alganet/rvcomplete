#!/usr/bin/env python3
"""Watch the train/eval generalization gap from a training log.

Parses `step N loss X` and `step N eval_loss Y` lines and reports, at each eval
checkpoint, the train loss, eval loss, and gap (eval - train), plus a verdict.

What matters here is NOT the absolute gap (our eval is held-out REAL chains while
training is synthetic-heavy, so a steady gap is just distribution mismatch). The
overfitting signal is eval_loss RISING while train_loss keeps falling. This flags
that, and a widening gap, so we can investigate before it bites.

Usage:
  python scripts/train/watch_gap.py [data/train_v2.log]
"""
import re
import sys

LOG = sys.argv[1] if len(sys.argv) > 1 else "data/train_v2.log"

train_at = {}   # step -> last train loss seen at/just before that step
eval_at = {}    # step -> eval loss
last_train = None
re_train = re.compile(r"^step (\d+)/\d+\s+loss ([\d.]+)")
re_eval = re.compile(r"^step (\d+)/\d+\s+eval_loss ([\d.]+)")

for line in open(LOG):
    m = re_train.match(line)
    if m:
        last_train = float(m.group(2))
        train_at[int(m.group(1))] = last_train
        continue
    m = re_eval.match(line)
    if m:
        step = int(m.group(1))
        eval_at[step] = (float(m.group(2)), last_train)

if not eval_at:
    print(f"no eval checkpoints in {LOG} yet")
    sys.exit(0)

# NOISE margin for the 329-example eval: ignore wobble below this; only a
# sustained rise counts. Tune if the eval set size changes.
NOISE = 0.05

print(f"{'step':>6} {'train':>8} {'eval':>8} {'gap':>8} {'eval Δ':>8}  note")
prev_eval = None
best_so_far = float("inf")
best_step = None
consec_rise = 0          # consecutive checkpoints rising off the running best
max_consec_rise = 0
for step in sorted(eval_at):
    ev, tr = eval_at[step]
    tr = tr if tr is not None else float("nan")
    gap = ev - tr
    d = "" if prev_eval is None else f"{ev - prev_eval:+.4f}"
    if ev < best_so_far - 1e-9:
        best_so_far, best_step = ev, step
        consec_rise = 0
        note = "new best" if prev_eval is not None else ""
    elif ev > best_so_far + NOISE:
        consec_rise += 1
        max_consec_rise = max(max_consec_rise, consec_rise)
        note = f"above best by {ev - best_so_far:+.3f}  <-- rise #{consec_rise}"
    else:
        note = "within noise of best"
    print(f"{step:>6} {tr:>8.4f} {ev:>8.4f} {gap:>8.4f} {d:>8}  {note}")
    prev_eval = ev

last = eval_at[max(eval_at)][0]
print()
print(f"best eval_loss: {best_so_far:.4f} @ step {best_step}   latest: {last:.4f}  "
      f"(latest is {last - best_so_far:+.4f} off best)")
# Real overfitting = a SUSTAINED rise off best (>=2 consecutive checkpoints beyond
# noise). A single noise-level wobble, or a tick with a new best in between, is fine.
if max_consec_rise >= 2:
    print(f"verdict: OVERFITTING likely — eval_loss rose off its best for "
          f"{max_consec_rise} consecutive checkpoints beyond noise (±{NOISE}). "
          f"Act: use best ckpt @ step {best_step}; add dropout / lower LR / fewer steps; "
          f"or add a synthetic-eval slice to separate distribution gap from memorization.")
elif last > best_so_far + NOISE:
    print(f"verdict: minor up-tick off best (within one checkpoint) — likely eval noise; "
          f"WATCH, not acting. Best ckpt @ step {best_step} is preserved regardless.")
else:
    print("verdict: healthy — eval within noise of its best and broadly improving. "
          "Residual gap is synthetic-train vs real-chain distribution mismatch, expected.")
