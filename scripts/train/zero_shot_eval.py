#!/usr/bin/env python3
"""Section 0 zero-shot capability checkpoint (and post-training eval).

Runs a candidate base model on held-out REAL completion prompts and reports the
three metrics the spec gates on (Section 7):
  - next-rule accuracy: does the model complete the next chained call with the
    correct, existing validator name?
  - hallucination rate: does it complete to a name NOT in the symbol table?
  - PHP syntactic validity: does prefix+completion+suffix lint clean (php -l)?

This is the gate from Section 0/PROMPT: "before committing, run the candidate
base zero-shot ... if it can't even produce syntactically valid PHP chains, pick
a different base." Reuse this same script after fine-tuning to measure lift.

FIM sentinels default to the StarCoder layout (Section 1). Override with
--fim "<begin>,<hole>,<end>" for other model families (e.g. DeepSeek-Coder).

Usage:
  python scripts/train/zero_shot_eval.py --model bigcode/starcoderbase-1b \
      --eval data/dataset/eval.jsonl --n 200
"""
import argparse
import json
import os
import re
import subprocess
import tempfile

FIM_FAMILIES = {
    "starcoder": ("<fim_prefix>", "<fim_suffix>", "<fim_middle>"),
    "qwen": ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"),
    "deepseek": ("<｜fim▁begin｜>", "<｜fim▁hole｜>", "<｜fim▁end｜>"),
}

METHOD_RE = re.compile(r"^[\s]*([A-Za-z_]\w*)")


def first_identifier(s: str) -> str | None:
    m = METHOD_RE.match(s)
    return m.group(1) if m else None


def op_before_cursor(prefix: str) -> str:
    """Which vocabulary applies at the cursor: '::' (builder) or '->' (chain)."""
    p = prefix.rstrip()
    if p.endswith("::"):
        return "::"
    if p.endswith("->"):
        return "->"
    return "::" if "::" in p[-4:] else "->"


def php_lint(code: str) -> bool:
    with tempfile.NamedTemporaryFile("w", suffix=".php", delete=False) as f:
        f.write("<?php $v = " + code + ";\n")
        path = f.name
    try:
        out = subprocess.run(["php", "-l", path], capture_output=True, text=True, timeout=10)
        return "No syntax errors" in out.stdout
    except Exception:
        return False
    finally:
        os.unlink(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None, help="optional LoRA adapter dir to apply on top of --model")
    ap.add_argument("--eval", default="data/dataset/eval.jsonl")
    ap.add_argument("--symbols", default="data/symbols/symbols.json")
    ap.add_argument("--n", type=int, default=200, help="max examples to evaluate")
    ap.add_argument("--kinds", default="infill_name,forward_name",
                    help="comma list of FIM kinds to evaluate (rule-completion kinds)")
    ap.add_argument("--max-new-tokens", type=int, default=24)
    ap.add_argument("--fim", default=None, help='override "begin,hole,end" sentinels')
    ap.add_argument("--family", default="starcoder", choices=list(FIM_FAMILIES))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--load-4bit", action="store_true", help="load in NF4 (matches training)")
    ap.add_argument("--skip-lint", action="store_true", help="skip per-example php -l (much faster)")
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.fim:
        fim_b, fim_s, fim_m = args.fim.split(",")
    else:
        fim_b, fim_s, fim_m = FIM_FAMILIES[args.family]

    symbols = json.load(open(args.symbols))
    builder_vocab = set(symbols["builder_methods"]) | set(symbols["terminal_static"])
    chain_vocab = set(symbols["chain_methods"]) | set(symbols["terminal_instance"])

    kinds = set(args.kinds.split(","))
    examples = []
    with open(args.eval) as fh:
        for line in fh:
            r = json.loads(line)
            if r.get("kind") in kinds:
                examples.append(r)
            if len(examples) >= args.n:
                break

    print(f"loading {args.model} (4bit={args.load_4bit}) ...")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model_kwargs = dict(trust_remote_code=True, torch_dtype=torch.float16)
    if args.load_4bit:
        from transformers import BitsAndBytesConfig
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
        )
        model_kwargs["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    if not args.load_4bit:
        model = model.to(args.device)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        print(f"applied LoRA adapter: {args.adapter}")
    model.eval()

    n = 0
    rule_correct = 0
    hallucinated = 0
    lint_ok = 0
    per_kind: dict[str, list] = {}

    for ex in examples:
        prompt = f"{fim_b}{ex['prefix']}{fim_s}{ex['suffix']}{fim_m}"
        ids = tok(prompt, return_tensors="pt").to(model.device)
        with torch.no_grad():
            gen = model.generate(**ids, max_new_tokens=args.max_new_tokens, do_sample=False,
                                 pad_token_id=tok.eos_token_id)
        completion = tok.decode(gen[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        # First newline / sentinel terminates a completion.
        completion = completion.split("\n")[0]

        gold = first_identifier(ex["middle"])
        pred = first_identifier(completion)
        op = op_before_cursor(ex["prefix"])
        vocab = builder_vocab if op == "::" else chain_vocab

        ok_rule = pred is not None and pred == gold
        is_hallu = pred is not None and pred not in vocab
        # Single-node objective: score the predicted IDENTIFIER inserted at the
        # cursor (one node), not the raw run-on completion.
        node = pred if pred else ""
        ok_lint = False if args.skip_lint else php_lint(ex["prefix"] + node + ex["suffix"])

        n += 1
        rule_correct += int(ok_rule)
        hallucinated += int(is_hallu)
        lint_ok += int(ok_lint)
        per_kind.setdefault(ex["kind"], [0, 0]); per_kind[ex["kind"]][0] += int(ok_rule); per_kind[ex["kind"]][1] += 1

    pct = lambda x: round(100 * x / n, 1) if n else 0.0
    result = {
        "model": args.model,
        "n": n,
        "next_rule_accuracy_pct": pct(rule_correct),
        "hallucination_rate_pct": pct(hallucinated),
        "php_valid_pct": pct(lint_ok),
        "per_kind_rule_accuracy": {k: round(100 * c / t, 1) for k, (c, t) in per_kind.items()},
    }
    print(json.dumps(result, indent=2))
    if args.report:
        json.dump(result, open(args.report, "w"), indent=2)
        print(f"-> {args.report}")


if __name__ == "__main__":
    main()
