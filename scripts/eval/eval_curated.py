#!/usr/bin/env python3
"""Developer-moment eval, scored on the constrained-decoding backbone.

Reads the curated scenarios (data/eval/curated.jsonl) and reports RANKING quality
per moment, with the constraint ON (the shipped product) and, for comparison, the
RAW model (free greedy completion) so the constraint's lift is visible:

  typeahead / wrapper  -> constrained top-1 and top-5 accuracy vs `intent`;
                          plus raw top-1 accuracy and raw hallucination rate.
  continuation/opener  -> validity (trivially ~100% constrained) + raw validity;
                          and (if --verify) harness-verified rate: the top-1
                          suggestion is arg-filled, spliced, and characterized
                          (constructs AND discriminates) via verify_suggestions.php.

Usage:
  python scripts/eval/eval_curated.py --base Qwen/Qwen2.5-Coder-0.5B \
      --adapter runs/qwen05b-adapter/best --family qwen --verify
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "constrain"))
import constrain as C  # noqa: E402
from constrain import Vocab, rank_completions, generate_free  # noqa: E402

FIM = {
    "qwen": ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"),
    "starcoder": ("<fim_prefix>", "<fim_suffix>", "<fim_middle>"),
    "deepseek": ("<｜fim▁begin｜>", "<｜fim▁hole｜>", "<｜fim▁end｜>"),
}


def harness_verify(open_items, sandbox=True):
    """open_items: list of {prefix,node,suffix}. Returns list of verdict dicts."""
    if not open_items:
        return []
    php = os.path.join(ROOT, "scripts", "eval", "verify_suggestions.php")
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False, dir="/tmp") as f:
        for it in open_items:
            f.write(json.dumps(it) + "\n")
        tmp = f.name
    disabled = ("exec,shell_exec,system,passthru,proc_open,popen,pcntl_exec,curl_exec,"
                "curl_multi_exec,fsockopen,pfsockopen,stream_socket_client,stream_socket_server,"
                "unlink,rmdir,rename,symlink,link,mail,putenv")
    net = []
    if sandbox and subprocess.run(["bash", "-c", "command -v unshare"], capture_output=True).returncode == 0:
        net = ["unshare", "-rn"]
    cmd = net + ["timeout", "--kill-after=5", str(30 + len(open_items)), "php",
                 "-d", "memory_limit=192M", "-d", f"disable_functions={disabled}",
                 "-d", f"open_basedir={ROOT}:/tmp", php]
    try:
        with open(tmp) as fin:
            r = subprocess.run(cmd, stdin=fin, capture_output=True, text=True, timeout=120 + len(open_items))
        out = [json.loads(l) for l in r.stdout.strip().splitlines() if l.strip()]
    except Exception as e:
        print(f"  (harness-verify failed: {e})")
        out = []
    finally:
        os.unlink(tmp)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--family", default="qwen", choices=list(FIM))
    ap.add_argument("--curated", default=os.path.join(ROOT, "data", "eval", "curated.jsonl"))
    ap.add_argument("--vocab", default=C.default_vocab_path())
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--load-4bit", action="store_true", default=True)
    ap.add_argument("--verify", action="store_true", help="run harness-verify for open contexts")
    ap.add_argument("--raw", action="store_true",
                    help="also free-generate per scenario to report raw (unconstrained) "
                         "validity/hallucination. Slow (85 generates); off by default.")
    ap.add_argument("--report", default=None)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    fim = FIM[args.family]
    vocab = Vocab(args.vocab)
    scenarios = [json.loads(l) for l in open(args.curated) if l.strip()]

    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16)
    model = AutoModelForCausalLM.from_pretrained(args.base, quantization_config=bnb,
                                                 device_map={"": 0}, trust_remote_code=True)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        print(f"adapter: {args.adapter}")
    model.eval()

    agg = defaultdict(lambda: defaultdict(int))   # mode -> metric -> count
    open_items, open_meta = [], []
    samples = []

    for s in scenarios:
        mode, intent = s["mode"], set(s["intent"])
        reject = set(s.get("reject", []))
        pfx, sfx = s["prefix"], s["suffix"]
        op = C.op_before_cursor(pfx)
        topk = rank_completions(model, tok, pfx, sfx, fim, vocab, k=args.k)
        top1 = topk[0] if topk else ""
        free_node = ""
        if args.raw:
            free_node, _ = generate_free(model, tok, pfx, sfx, fim)
            free_valid = vocab.is_valid(op, free_node) if free_node else False
            agg[mode]["raw_valid"] += int(free_valid)
            agg[mode]["raw_hallu"] += int(bool(free_node) and not free_valid)

        agg[mode]["n"] += 1
        # Idiomatic-rejection: top-1 must not be a forbidden continuation. Tracked
        # across every mode that declares a `reject` set (lower is better).
        if reject:
            agg[mode]["rej_n"] += 1
            violated = top1 in reject
            agg[mode]["rej_violation"] += int(violated)
            if violated and len(samples) < 30:
                samples.append(f"  !! {pfx!r:34} -> top1={top1!r:14} REJECTED (forbidden: {sorted(reject & set(topk))})")
        # `insert` (FIM-middle) is scored like typeahead/wrapper: exact top-1/top5
        # against intent, but with a populated suffix exercising both-sides FIM.
        if mode in ("typeahead", "wrapper", "insert"):
            agg[mode]["c_top1"] += int(top1 in intent)
            agg[mode]["c_top5"] += int(bool(intent & set(topk)))
            agg[mode]["raw_top1"] += int(free_node in intent)
            if len(samples) < 18:
                mark = "OK" if top1 in intent else "  "
                samples.append(f"  {mark} {pfx!r:34} -> top1={top1!r:14} top5={topk}  (want {sorted(intent)})")
        else:  # continuation / opener -> constrained validity is by construction
            agg[mode]["c_valid"] += int(bool(top1))
            open_items.append({"prefix": pfx, "node": top1, "suffix": sfx})
            open_meta.append((mode, pfx, top1))

    if args.verify and open_items:
        verdicts = harness_verify(open_items)
        for (mode, pfx, node), v in zip(open_meta, verdicts):
            agg[mode]["hv_n"] += 1
            agg[mode]["hv_construct"] += int(bool(v.get("construct")))
            agg[mode]["hv_discriminate"] += int(bool(v.get("discriminates")))
            if len(samples) < 30:
                tag = "construct+discrim" if v.get("discriminates") else ("constructs" if v.get("construct") else "FAILS")
                samples.append(f"  .. {pfx!r:30} -> {node!r:16} [{tag}]")

    def pct(a, b):
        return round(100 * a / b, 1) if b else 0.0

    print("\n=== developer-moment eval (constrained backbone) ===")
    report = {"adapter": args.adapter, "by_mode": {}}
    rej_n_total = rej_v_total = 0
    for mode in ["typeahead", "wrapper", "insert", "wrapper_inner", "continuation", "opener"]:
        m = agg.get(mode)
        if not m:
            continue
        n = m["n"]
        row = {"n": n}
        if args.raw:
            row["raw_valid_pct"] = pct(m["raw_valid"], n)
            row["raw_hallucination_pct"] = pct(m["raw_hallu"], n)
        if mode in ("typeahead", "wrapper", "insert"):
            row["constrained_top1_pct"] = pct(m["c_top1"], n)
            row["constrained_top5_pct"] = pct(m["c_top5"], n)
            if args.raw:
                row["raw_top1_pct"] = pct(m["raw_top1"], n)
        else:
            row["constrained_validity_pct"] = pct(m["c_valid"], n)
            if m.get("hv_n"):
                row["harness_construct_pct"] = pct(m["hv_construct"], m["hv_n"])
                row["harness_discriminate_pct"] = pct(m["hv_discriminate"], m["hv_n"])
        # Idiomatic-rejection rollup (lower is better; 0 = no forbidden top-1).
        if m.get("rej_n"):
            row["reject_n"] = m["rej_n"]
            row["reject_violation_pct"] = pct(m["rej_violation"], m["rej_n"])
            rej_n_total += m["rej_n"]
            rej_v_total += m["rej_violation"]
        report["by_mode"][mode] = row
        print(f"\n[{mode}] n={n}")
        for k, val in row.items():
            if k != "n":
                print(f"    {k:28} {val}")

    if rej_n_total:
        overall = pct(rej_v_total, rej_n_total)
        report["reject_overall"] = {"n": rej_n_total, "violations": rej_v_total,
                                    "violation_pct": overall}
        print(f"\n[idiomatic-rejection] {rej_v_total}/{rej_n_total} forbidden top-1 "
              f"({overall}% violation; target ~0)")

    print("\n--- sample completions ---")
    for ln in samples:
        print(ln)

    if args.report:
        json.dump(report, open(args.report, "w"), indent=2)
        print(f"\n-> {args.report}")


if __name__ == "__main__":
    main()
