#!/usr/bin/env python3
"""QLoRA fine-tuning for the GTX 1060 (6 GB, Pascal CC 6.1) — Section 4.

Manual PyTorch training loop (NOT transformers.Trainer): the asdf-built Python
3.10 here lacks the _bz2/_lzma/_sqlite3 stdlib modules, and both `datasets` and
`transformers.Trainer` import them. The manual loop also gives tight control
over memory so it can't hang WSL.

Card-dictated config (Section 4):
  - 4-bit NF4 base (bitsandbytes), compute dtype fp16. NF4 needs only CC>=6.0.
  - sequence length capped at 512 (biggest VRAM lever).
  - batch size 1 + gradient accumulation.
  - gradient checkpointing ON.
  - paged AdamW 8-bit optimizer (survives optimizer-state spikes on 6 GB).

Trains a LoRA adapter only; loss is causal-LM over the full FIM sequence,
assembled from the dataset's neutral prefix/suffix/middle fields with the
model's own FIM sentinels (--fim-family).

Usage:
  python scripts/train/train_qlora.py --model Qwen/Qwen2.5-Coder-0.5B \
      --fim-family qwen --out runs/adapter --epochs 3
  # smoke test:
  python scripts/train/train_qlora.py --model Qwen/Qwen2.5-Coder-0.5B --out runs/smoke --max-steps 20
"""
import argparse
import json
import math
import os
import re

# Reduce CUDA fragmentation OOM on the small 6 GB card.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

FIM = {
    "qwen": ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"),
    "starcoder": ("<fim_prefix>", "<fim_suffix>", "<fim_middle>"),
    "deepseek": ("<｜fim▁begin｜>", "<｜fim▁hole｜>", "<｜fim▁end｜>"),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--train", default="data/dataset/train.jsonl")
    ap.add_argument("--eval", default="data/dataset/eval.jsonl")
    ap.add_argument("--out", default="runs/adapter")
    ap.add_argument("--resume-adapter", default=None,
                    help="continue training from an existing LoRA adapter dir instead of fresh init")
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=4,
                    help="micro-batch size; 0.5B at seq512 fits several in 6GB")
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--grad-checkpointing", action="store_true",
                    help="recompute activations to save VRAM. Slow (CPU-bound) on Pascal; "
                         "only needed for larger bases. Leave OFF for ~0.5-1B on this card.")
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--max-steps", type=int, default=-1, help="cap optimizer steps (smoke test)")
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=50, help="held-out eval-loss cadence (steps)")
    ap.add_argument("--eval-subset", type=int, default=400, help="cap eval examples for speed")
    ap.add_argument("--num-samples", type=int, default=24, help="held-out completions to print each eval")
    ap.add_argument("--fim-family", default="qwen", choices=list(FIM))
    args = ap.parse_args()

    import torch
    from bitsandbytes.optim import PagedAdamW8bit
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from torch.utils.data import DataLoader, Dataset
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                              DataCollatorForLanguageModeling, get_cosine_schedule_with_warmup)

    fim_b, fim_s, fim_m = FIM[args.fim_family]
    device = "cuda"

    # --- base model, 4-bit NF4 ---
    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
    )
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, quantization_config=bnb, device_map={"": 0}, trust_remote_code=True)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=args.grad_checkpointing)
    model.config.use_cache = False

    if args.resume_adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.resume_adapter, is_trainable=True)
        print(f"resumed from adapter: {args.resume_adapter}")
    else:
        lora = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
                          bias="none", task_type="CAUSAL_LM", target_modules=auto_target_modules(model))
        model = get_peft_model(model, lora)
    model.print_trainable_parameters()

    # --- data (no `datasets` lib) ---
    def load_fim(path):
        rows = []
        with open(path) as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                text = f"{fim_b}{r['prefix']}{fim_s}{r['suffix']}{fim_m}{r['middle']}{tok.eos_token}"
                enc = tok(text, truncation=True, max_length=args.seq_len)
                rows.append({"input_ids": enc["input_ids"], "attention_mask": enc["attention_mask"]})
        return rows

    class JsonlFim(Dataset):
        def __init__(self, rows): self.rows = rows
        def __len__(self): return len(self.rows)
        def __getitem__(self, i): return self.rows[i]

    # Qualitative samples reflect the SHIPPED product: constrained top-k ranking
    # on curated developer moments (type-ahead, semantic keys, continuations) —
    # NOT free greedy generation on the ambiguous bare `v::` opener (which made
    # earlier samples uninformative and showed <|fim_|>/->assert run-on tails).
    import sys as _sys
    _sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "constrain"))
    import constrain as _C
    from constrain import Vocab as _Vocab, rank_completions as _rank
    _vocab = _Vocab(_C.default_vocab_path())

    def load_curated():
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..",
                            "data", "eval", "curated.jsonl")
        return [json.loads(l) for l in open(path) if l.strip()]

    _curated = load_curated()

    def _stratified(rows, n):
        # round-robin across modes so the panel always spans every developer moment
        by = {}
        for r in rows:
            by.setdefault(r["mode"], []).append(r)
        out, modes, i = [], list(by), 0
        while len(out) < n and any(by.values()):
            bucket = by[modes[i % len(modes)]]
            if bucket:
                out.append(bucket.pop(0))
            i += 1
        return out

    _panel = _stratified(list(_curated), args.num_samples)
    # Metric set: the early-warning signal = ALL reject-bearing scenarios (the thing we
    # watch) + a strided typeahead sample (a no-regression check). Kept small so each
    # checkpoint stays fast; scored with a lighter prefilter (top-1 trend, not exact eval).
    _rej_rows = [r for r in _curated if r.get("reject")]
    _ta_rows = [r for r in _curated if r["mode"] == "typeahead" and not r.get("reject")]
    _metric_rows = _rej_rows + _ta_rows[::max(1, len(_ta_rows) // 12)][:12]
    _prev = {}

    @torch.no_grad()
    def sample():
        model.eval()
        prev = model.config.use_cache
        model.config.use_cache = True

        def rank(p, prefilter=20):
            return _rank(model, tok, p["prefix"], p["suffix"], (fim_b, fim_s, fim_m),
                         _vocab, k=3, prefilter=prefilter, device=device)

        # --- aggregate metrics over the reject/typeahead set (early-warning signal) ---
        a = {"rej_n": 0, "rej_bad": 0, "hit_n": 0, "hit": 0, "wi_n": 0, "wi_bad": 0}
        for p in _metric_rows:
            top1 = (rank(p, prefilter=8) or [""])[0]
            intent, reject = set(p.get("intent") or []), set(p.get("reject") or [])
            if intent:
                a["hit_n"] += 1; a["hit"] += int(top1 in intent)
            if reject:
                a["rej_n"] += 1; a["rej_bad"] += int(top1 in reject)
            if p["mode"] == "wrapper_inner":
                a["wi_n"] += 1; a["wi_bad"] += int(top1 in reject)
        pc = lambda x, y: f"{100*x/y:.0f}%" if y else "-"
        d = f" (Δ{a['rej_bad'] - _prev['rej_bad']:+d})" if _prev else ""
        warn = "  <<< REJECT ROSE" if _prev and a["rej_bad"] > _prev["rej_bad"] else ""
        print(f"  metrics: reject {a['rej_bad']}/{a['rej_n']}{d}  "
              f"intent-top1 {pc(a['hit'], a['hit_n'])}  "
              f"wrap-inner-bad {a['wi_bad']}/{a['wi_n']}{warn}", flush=True)
        _prev.update(a)

        # --- readable panel (reject violations flagged inline) ---
        print("  --- samples (constrained top-3; !! = reject violation) ---", flush=True)
        for p in _panel:
            topk = rank(p)
            intent, reject = set(p.get("intent") or []), set(p.get("reject") or [])
            top1 = topk[0] if topk else ""
            mark = "!! " if (reject and top1 in reject) else \
                   ("OK " if intent and top1 in intent else ("   " if intent else ".. "))
            print(f"  {mark}[{p['mode'][:4]}] {p['prefix']!r:34} -> {topk}", flush=True)
        model.config.use_cache = prev
        model.train()

    train_rows = load_fim(args.train)
    eval_rows = load_fim(args.eval)[: args.eval_subset]
    print(f"train examples: {len(train_rows)}  eval examples: {len(eval_rows)}")
    collator = DataCollatorForLanguageModeling(tok, mlm=False)
    loader = DataLoader(JsonlFim(train_rows), batch_size=args.batch_size, shuffle=True,
                        collate_fn=collator, num_workers=0)
    eval_loader = DataLoader(JsonlFim(eval_rows), batch_size=args.batch_size, shuffle=False,
                             collate_fn=collator, num_workers=0)

    @torch.no_grad()
    def evaluate():
        model.eval()
        tot_loss, tot_tok = 0.0, 0
        for b in eval_loader:
            b = {k: v.to(device) for k, v in b.items()}
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out = model(**b)
            # token-weighted mean over non-ignored (-100) label positions
            ntok = (b["labels"] != -100).sum().item()
            tot_loss += out.loss.item() * ntok
            tot_tok += ntok
        model.train()
        return tot_loss / max(tot_tok, 1)

    # --- optimizer / schedule ---
    steps_per_epoch = math.ceil(len(loader) / args.grad_accum)
    total_steps = args.max_steps if args.max_steps > 0 else int(steps_per_epoch * args.epochs)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = PagedAdamW8bit(trainable, lr=args.lr)
    sched = get_cosine_schedule_with_warmup(opt, int(total_steps * args.warmup_ratio), total_steps)
    scaler = torch.amp.GradScaler("cuda")

    os.makedirs(args.out, exist_ok=True)
    best_dir = os.path.join(args.out, "best")
    model.train()
    step = 0
    micro = 0
    running = 0.0
    best_eval = float("inf")
    done = False
    # Baseline eval loss + samples before any training (step 0).
    print(f"step 0/{total_steps}  eval_loss {evaluate():.4f}  (pre-training baseline)", flush=True)
    sample()
    for epoch in range(math.ceil(args.epochs)):
        if done:
            break
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.float16):
                loss = model(**batch).loss / args.grad_accum
            scaler.scale(loss).backward()
            running += loss.item() * args.grad_accum
            micro += 1
            if micro % args.grad_accum == 0:
                scaler.step(opt)
                scaler.update()
                sched.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                if step % args.log_every == 0:
                    avg = running / (args.grad_accum * args.log_every)
                    mem = torch.cuda.max_memory_allocated() / 1e9
                    print(f"step {step}/{total_steps}  loss {avg:.4f}  lr {sched.get_last_lr()[0]:.2e}  peakVRAM {mem:.2f}GB", flush=True)
                    running = 0.0
                if step % args.eval_every == 0:
                    el = evaluate()
                    flag = ""
                    if el < best_eval:
                        best_eval = el
                        model.save_pretrained(best_dir)
                        flag = " *best (saved)"
                    print(f"step {step}/{total_steps}  eval_loss {el:.4f}{flag}", flush=True)
                    sample()
                if step % args.save_every == 0:
                    model.save_pretrained(args.out)
                if step >= total_steps:
                    done = True
                    break

    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    json.dump(vars(args), open(args.out + "/train_config.json", "w"), indent=2)
    print(f"adapter saved -> {args.out}  (peak VRAM {torch.cuda.max_memory_allocated()/1e9:.2f} GB)")


def auto_target_modules(model):
    import torch.nn as nn
    try:
        import bitsandbytes as bnb
        types = (nn.Linear, bnb.nn.Linear4bit)
    except Exception:
        types = (nn.Linear,)
    names = set()
    for name, m in model.named_modules():
        if isinstance(m, types):
            leaf = name.split(".")[-1]
            if leaf not in ("lm_head", "embed_out"):
                names.add(leaf)
    return sorted(names)


if __name__ == "__main__":
    main()
