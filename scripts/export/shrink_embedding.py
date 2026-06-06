#!/usr/bin/env python3
"""Shrink the tied input-embedding / lm_head (Section 6, size pass).

The q4f16 export leaves `model.embed_tokens.weight` at fp16 — 272 MB, 57% of the
download — because Qwen TIES it: one tensor feeds both the input `Gather` and the
output `lm_head` MatMul (via a `Transpose`), and the int4 MatMul pass only touches
MatMuls whose weight is a raw initializer (the lm_head's is a Transpose output, so
it was skipped). The official onnx-community q4f16 is identical (483 MB) for the
same reason.

To go below that floor we UNTIE (bake `embed.T` as the lm_head's own initializer,
so the int4 pass can quantize it) and quantize BOTH copies:
  - lm_head  -> int4 (MatMulNBits, same recipe as the other matmuls)
  - embedding-> int8, per-row symmetric, dequantized AFTER the Gather so only the
    looked-up rows are reconstructed:  Gather(int8) -> Cast(f16) -> Mul(scale[ids]).
    (opset-14 safe; no sub-byte ops. INT4 Gather needs opset-21 kernels ORT-Web
    doesn't ship, so the embedding stays int8.)

Ranking reads the lm_head logits, so this directly touches product quality — always
compare against the baseline with scripts/eval before shipping a shrunk model.

Usage:
  python scripts/export/shrink_embedding.py \
      --src demo/model3/onnx/model_q4f16.onnx \
      --out demo/model4/onnx/model_q4f16.onnx
  # then copy the model3/ tokenizer+config+rvc_vocab alongside it.
"""
import argparse
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def _init_index(graph, name):
    for i, init in enumerate(graph.initializer):
        if init.name == name:
            return i
    raise KeyError(name)


def _node(graph, name):
    for n in graph.node:
        if n.name == name:
            return n
    raise KeyError(name)


def untie_lm_head(model):
    """Give the lm_head its own fp16 weight initializer (= embed.T) and drop the
    shared Transpose, so the int4 quantizer will pick it up as an initializer-B
    MatMul. The Gather keeps consuming the original embedding tensor."""
    g = model.graph
    emb = numpy_helper.to_array(g.initializer[_init_index(g, "model.embed_tokens.weight")])
    Wt = np.ascontiguousarray(emb.T)                       # [H, V] for hidden[*,H] @ W
    g.initializer.append(numpy_helper.from_array(Wt, name="lm_head.weight"))
    mm = _node(g, "/lm_head/MatMul")
    mm.input[1] = "lm_head.weight"
    g.node.remove(_node(g, "Transpose_6788"))
    print(f">> untied lm_head: baked lm_head.weight {list(Wt.shape)} fp16, dropped Transpose")


def quantize_lm_head_int4(model, block_size=32):
    """Int4 the freshly-untied lm_head (and only it — the layer matmuls are already
    MatMulNBits, the attention matmuls have no initializer)."""
    from onnxruntime.quantization.matmul_4bits_quantizer import MatMul4BitsQuantizer
    q = MatMul4BitsQuantizer(model, block_size=block_size, is_symmetric=True)
    q.process()
    print(">> int4-quantized lm_head (MatMulNBits)")
    return q.model.model


def quantize_embedding_int8(model):
    """Per-row symmetric int8 for the embedding table, dequantized after the Gather
    so only the gathered rows are reconstructed (Gather -> Cast -> Mul scale[ids])."""
    g = model.graph
    idx = _init_index(g, "model.embed_tokens.weight")
    emb = numpy_helper.to_array(g.initializer[idx]).astype(np.float32)   # [V, H]
    absmax = np.abs(emb).max(axis=1)
    scale = np.where(absmax == 0, 1.0, absmax / 127.0).astype(np.float32)
    q = np.round(emb / scale[:, None]).clip(-127, 127).astype(np.int8)   # [V, H]

    del g.initializer[idx]
    g.initializer.append(numpy_helper.from_array(q, name="embed.int8"))
    g.initializer.append(numpy_helper.from_array(scale.astype(np.float16), name="embed.scale"))
    g.initializer.append(numpy_helper.from_array(np.array([-1], dtype=np.int64), name="embed.unsq_axes"))

    gather = _node(g, "/model/embed_tokens/Gather")
    orig_out = gather.output[0]
    gather.input[0] = "embed.int8"
    gather.output[0] = "embed.gathered.int8"
    new_nodes = [
        helper.make_node("Cast", ["embed.gathered.int8"], ["embed.gathered.f16"],
                         to=TensorProto.FLOAT16, name="embed/Cast"),
        helper.make_node("Gather", ["embed.scale", "input_ids"], ["embed.scale.rows"],
                         name="embed/ScaleGather"),
        helper.make_node("Unsqueeze", ["embed.scale.rows", "embed.unsq_axes"],
                         ["embed.scale.col"], name="embed/Unsqueeze"),
        helper.make_node("Mul", ["embed.gathered.f16", "embed.scale.col"], [orig_out],
                         name="embed/Dequant"),
    ]
    # insert right after the Gather to keep the graph topologically ordered
    pos = list(g.node).index(gather) + 1
    for k, nd in enumerate(new_nodes):
        g.node.insert(pos + k, nd)
    print(f">> int8 embedding: {q.shape} table + per-row fp16 scale, dequant after Gather")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="demo/model3/onnx/model_q4f16.onnx")
    ap.add_argument("--out", default="demo/model4/onnx/model_q4f16.onnx")
    ap.add_argument("--block-size", type=int, default=32)
    args = ap.parse_args()

    import os
    print(f">> loading {args.src} ({os.path.getsize(args.src)/1e6:.1f} MB)")
    model = onnx.load(args.src)

    untie_lm_head(model)
    model = quantize_lm_head_int4(model, args.block_size)
    quantize_embedding_int8(model)

    model.opset_import[0].version = max(model.opset_import[0].version, 14)
    onnx.checker.check_model(model, full_check=False)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    onnx.save_model(model, args.out, save_as_external_data=False)
    print(f">> wrote {args.out} ({os.path.getsize(args.out)/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
