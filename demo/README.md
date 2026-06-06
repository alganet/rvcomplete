# Demo — in-browser autocomplete

Serves the fine-tuned model with `transformers.js` + ONNX Runtime Web (WebGPU
primary, WASM fallback). Inference uses the model's own FIM sentinels (Qwen by
default — Section 1) and applies the decode constraint (Section 5) so every
suggestion is a real validator.

## Build the model

```bash
.venv/bin/python scripts/export/export_onnx.py \
  --base Qwen/Qwen2.5-Coder-0.5B --adapter runs/qwen05b-affinity3/best \
  --out demo/model5 --family qwen
.venv/bin/python scripts/export/shrink_embedding.py \
  --src demo/model5/onnx/model_q4f16.onnx --out demo/model5/onnx/model_q4f16.onnx
```

This merges the LoRA adapter, exports the merged decoder to ONNX (with KV-cache
I/O), int4-quantizes the MatMuls, shrinks the embedding/lm_head, and lays the
result out for transformers.js:

```
demo/model5/
  config.json, tokenizer.json, vocab.json, merges.txt, ...   # model + tokenizer
  onnx/model_q4f16.onnx                                       # int4 decoder, inline (dtype:'q4f16')
  rvc_vocab.json                                             # { fim, builder[], chain[] }
```

`rvc_vocab.json` is the **same canonical suggestion vocabulary** the Python
backbone and eval use (`data/symbols/suggest_vocab.json`): all real rules per
cursor position, minus terminals and the fused `key*`/`property*` traps. The
browser ranks/snaps from an identical allowed set.

## Run (local dev)

WebGPU and WASM both require the files to be served over HTTP (not `file://`):

```bash
cd demo && python3 -m http.server 8000
# open http://localhost:8000   (localhost -> loads the local ./model5)
```

Type a chain (e.g. `v::numericVal()->` or `v::ema`) and press `Tab` to accept the
completion at the cursor; it scaffolds `()->` and re-completes the next node.

## Publish (Hugging Face Hub + GitHub Pages)

The ~424 MB bundle is gitignored — it lives on the Hub, and the published page fetches
it from there. `index.html` switches host by origin: `localhost` loads the local
`./model5`; anywhere else loads `alganet/rvcomplete` from the Hub. Upload it preserving
the `onnx/` layout transformers.js expects:

```bash
../.venv/bin/hf auth login                                  # once
../.venv/bin/hf upload alganet/rvcomplete model5 . --repo-type model
```

GitHub Pages serves only `index.html`, deployed by `.github/workflows/pages.yml` on
push to `main` (Settings → Pages → Source = GitHub Actions). See the root README's
"Publishing" section.

## Decode constraint (ranking backbone)

The browser is a direct port of `scripts/constrain/constrain.py::rank_completions`.
Validity is *free* — every suggestion is a real rule from `rvc_vocab.json` for the
cursor's `::`/`->` position — so the model's job is to **rank**. `index.html`'s
`rank()` runs **one forward pass** over the FIM prompt (via `AutoModelForCausalLM`,
not the text-generation pipeline), reads the next-token logits, and orders the
prefix-filtered candidates by their first-remainder-token logit (`v::ema` → `email`).
When two candidates share the winning first token (e.g. `key` / `keyOptional` /
`keyExists` / `keySet`), a bounded mean-log-prob tie-break decides between them.

This replaces the earlier free-generation + vocab-snap loop (up to 16 autoregressive
decode steps per keystroke): ranking is one forward in the common case, eliminating
both the latency and the type-while-erasing flicker (a monotonic request id drops any
result a newer keystroke has superseded). It also makes the browser ranking identical
in spirit to the Python backbone.

> The shipped bundle is ~424 MB: `q4f16` (int4 matmuls + fp16 KV cache) plus the
> `shrink_embedding.py` pass that unties and int4s the lm_head and int8s Qwen's large
> (151 936-row) input embedding — the table the MatMul-only int4 pass would otherwise
> leave in fp32 and which dominated the earlier ~760 MB int4-only bundle.
