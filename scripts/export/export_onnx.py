#!/usr/bin/env python3
"""Export pipeline — Section 6.

  1. Merge the LoRA adapter into the base weights.
  2. Export to ONNX via Optimum (merged decoder with KV-cache I/O).
  3. Quantize int4 (MatMul weight-only) for the browser download/memory budget.
  4. Lay out for transformers.js (onnx/ subdir, dtype-named files) and emit the
     canonical decode-constraint vocab (the same suggest_vocab the eval/backbone
     use, so the browser ranks from an identical allowed set).

Inference uses the model's own FIM sentinels (Qwen by default — Section 1).

Usage:
  python scripts/export/export_onnx.py \
      --base Qwen/Qwen2.5-Coder-0.5B --adapter runs/qwen05b-v2/best \
      --out demo/model --quant int4 --family qwen
"""
import argparse
import glob
import json
import os
import shutil
import subprocess

FIM = {
    "qwen": {"prefix": "<|fim_prefix|>", "suffix": "<|fim_suffix|>", "middle": "<|fim_middle|>"},
    "starcoder": {"prefix": "<fim_prefix>", "suffix": "<fim_suffix>", "middle": "<fim_middle>"},
    "deepseek": {"prefix": "<｜fim▁begin｜>", "suffix": "<｜fim▁hole｜>", "middle": "<｜fim▁end｜>"},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Qwen/Qwen2.5-Coder-0.5B")
    ap.add_argument("--adapter", default="runs/qwen05b-v3/best")
    ap.add_argument("--out", default="demo/model2")
    ap.add_argument("--family", default="qwen", choices=list(FIM))
    ap.add_argument("--vocab", default="data/symbols/suggest_vocab.json")
    ap.add_argument("--symbols", default="data/symbols/symbols.json")
    ap.add_argument("--merged-dir", default="runs/merged")
    ap.add_argument("--skip-merge", action="store_true", help="reuse an existing merged-dir")
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.base, trust_remote_code=True)

    # 1) merge adapter -> base (fp16)
    if not args.skip_merge:
        print(">> merging LoRA adapter into base ...")
        base = AutoModelForCausalLM.from_pretrained(
            args.base, torch_dtype=torch.float16, trust_remote_code=True)
        merged = PeftModel.from_pretrained(base, args.adapter).merge_and_unload()
        os.makedirs(args.merged_dir, exist_ok=True)
        merged.save_pretrained(args.merged_dir)
        tok.save_pretrained(args.merged_dir)
        del base, merged

    # 2) fp16 ONNX export ON GPU. Optimum traces the model's real fp16 forward, so
    #    Qwen's RMSNorm is exported correctly (onnxconverter_common's graph-level
    #    fp16 conversion mangles it, producing type-mismatched / broken graphs).
    print(">> exporting fp16 ONNX on GPU (optimum-cli) ...")
    stage = args.out + "_stage"
    import sys
    optimum_cli = os.path.join(os.path.dirname(sys.executable), "optimum-cli")
    if not os.path.exists(optimum_cli):
        optimum_cli = "optimum-cli"   # fall back to PATH
    # optimum EXPORTS the graph fine, but its post-export VALIDATION forks a worker
    # that dies on a WSL2 CUDA-IPC race (_new_shared_cuda: invalid resource handle),
    # so the CLI returns non-zero even though model.onnx is complete. We re-quantize
    # the graph ourselves, so that validation failure is benign: success == the file
    # exists. Retry only if the file is actually missing.
    onnx_out = os.path.join(stage, "model.onnx")
    env = dict(os.environ, OMP_NUM_THREADS="1")
    cmd = [optimum_cli, "export", "onnx", "--model", args.merged_dir,
           "--task", "text-generation-with-past", "--device", "cuda",
           "--dtype", "fp16", stage]
    for attempt in range(1, 4):
        if os.path.exists(onnx_out):
            break                                  # graph produced (validation may have failed — fine)
        shutil.rmtree(stage, ignore_errors=True)
        subprocess.run(cmd, env=env)
        if not os.path.exists(onnx_out):
            print(f">> optimum export attempt {attempt}/3 produced no graph; retrying ...")
    if not os.path.exists(onnx_out):
        raise SystemExit("optimum-cli GPU export failed after 3 attempts")

    # 3) int4-quantize the matmuls -> q4f16 (fp16 KV/embeddings + 4-bit weights).
    out, onnx_dir = args.out, os.path.join(args.out, "onnx")
    os.makedirs(onnx_dir, exist_ok=True)
    print(">> int4 (q4f16) quantization ...")
    quantize_int4(os.path.join(stage, "model.onnx"), os.path.join(onnx_dir, "model_q4f16.onnx"))

    # 4) tokenizer + config at root (skip the big fp16 graph we just quantized).
    for f in os.listdir(stage):
        if f.endswith(".onnx") or ".onnx_data" in f or f.endswith(".onnx.data"):
            continue
        shutil.copy(os.path.join(stage, f), os.path.join(out, f))
    shutil.rmtree(stage, ignore_errors=True)

    # transformers.js must allocate the empty KV cache as fp16 (matches the model);
    # without this it feeds fp32 and OrtRun fails on a dtype mismatch.
    cfg_path = os.path.join(out, "config.json")
    cfg = json.load(open(cfg_path))
    cfg["transformers.js_config"] = {"kv_cache_dtype": {"q4f16": "float16", "fp16": "float16"}}
    json.dump(cfg, open(cfg_path, "w"), indent=2)

    # 5) decode-constraint vocab + per-method arity (needs_args) so the demo can
    #    confirm the structural paren (name( vs name()) when type-ahead snapping
    #    changes the identifier. The model emits the structure; this is the net.
    sv = json.load(open(args.vocab))
    bsig = json.load(open(args.symbols))["builder"]

    def needs_args(method):
        params = bsig.get(method, {}).get("params")
        return bool(params) and any(
            not x.get("has_default") and not x.get("optional") and not x.get("variadic")
            for x in params)

    allm = sorted(set(sv["builder"]) | set(sv["chain"]))
    json.dump({
        "fim": FIM[args.family],
        "builder": sorted(set(sv["builder"])),
        "chain": sorted(set(sv["chain"])),
        "needs_args": [m for m in allm if needs_args(m)],
    }, open(os.path.join(out, "rvc_vocab.json"), "w"), indent=2)

    print(f">> done. {out}/onnx/model_q4f16.onnx + config(kv_cache_dtype=float16) + rvc_vocab(needs_args)")
    print(f">> serve {out}/ via transformers.js (demo/index.html, dtype 'q4f16')")


def quantize_int4(src: str, dst: str) -> None:
    """4-bit weight-only quantization of the ONNX MatMuls (onnxruntime).

    Saved as a SINGLE inline file (no .onnx_data sidecar): ONNX Runtime Web loads
    external-data models unreliably (sessions abort with an opaque numeric error),
    and the ~790 MB int4 graph is well under protobuf's 2 GB inline limit.
    """
    import onnx
    from onnxruntime.quantization.matmul_4bits_quantizer import MatMul4BitsQuantizer

    model = onnx.load(src)
    # NOTE: accuracy_level=4 (int8-activation MatMulNBits, the WebGPU DP4A path)
    # was tried as a speed lever and DEGRADED a 0.5B too far — generation came out
    # empty. Default precision keeps the matmuls correct AND they already run on
    # the WebGPU EP, so there is no quant speedup to chase here.
    quant = MatMul4BitsQuantizer(model, block_size=32, is_symmetric=True)
    quant.process()
    onnx.save_model(quant.model.model, dst, save_as_external_data=False)
    print(f"   int4 (inline) -> {dst}")


if __name__ == "__main__":
    main()
