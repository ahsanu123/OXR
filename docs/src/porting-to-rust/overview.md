# Overview: Why Candle, Clap, and Axum — and What We're Actually Porting

> **Scope note.** This chapter is a design/porting *blueprint*, not shipped
> code: there is no Rust implementation in this repository today. Every code
> sample here is illustrative — it shows the right shapes, crates, and APIs
> to use, written against the real OXR-1.0 weights (verified against the
> model's published `config.json`/`modeling_oxr.py` on Hugging Face), but you
> should expect to debug numerical details (exact tensor layouts, attention
> masking, rotary embedding conventions) against the reference PyTorch
> implementation as you go. That reference-matching work — not the Rust
> syntax — is the hard part of any model port, and this chapter is written
> to prepare you for exactly that.

This chapter is for a developer who already knows Rust well but has never
ported a neural network from a Python/PyTorch ecosystem before. If you've
never asked "wait, how does the *crop of a table* turn into *a tensor the
model can read*, and how does *the model's raw output tensor* turn back into
*an HTML table*?" — this chapter answers exactly that, twice (once for
images in, once for text out), using OXR as the concrete example.

## The target: an `oxr-rs` binary with two faces

We're building one Rust binary that can run two ways, both calling the same
inference core:

```text
oxr-rs parse document.pdf --out ./out/          # clap: local, no HTTP at all
oxr-rs serve --port 8000                        # axum: HTTP API, like `oxr serve`
```

This mirrors a pattern you may already know from Rust CLIs that also embed a
server (e.g. many `sqlx`/`meilisearch`-style tools): **one `clap` app, with
subcommands, where only one of those subcommands happens to start a
long-running `axum` server** — everything else (model loading, preprocessing,
inference, postprocessing) is the same shared library code either way.

## Why Candle

[`candle`](https://github.com/huggingface/candle) is Hugging Face's Rust
tensor/neural-network framework. The three reasons it's the right fit here,
specifically:

1. **It's the native way to load the exact weights OXR-1.0 ships.** OXR-1.0's
   weights are published as `.safetensors` — Candle reads `.safetensors`
   natively via `candle_core::safetensors` with zero conversion step. You are
   not writing a converter to some other runtime's weight format first.
2. **Its building blocks map almost 1:1 onto PyTorch's.** `candle_nn::Linear`,
   `candle_nn::LayerNorm`, `candle_nn::VarBuilder` (for walking a weights
   file by name, exactly like PyTorch's `state_dict`), and `Tensor` ops
   (`matmul`, `softmax`, `reshape`, `narrow`, ...) exist with very similar
   semantics to their `torch.nn`/`torch.Tensor` counterparts — reading
   `modeling_oxr.py` next to your Rust port, line by line, stays tractable.
3. **A large fraction of the text backbone is already written for you.**
   OXR's language model half is a stock
   **Qwen3-0.6B-Base** (confirmed by OXR-1.0's `config.json`:
   `"llm_config": {"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"], ...}`),
   and `candle-transformers` ships a maintained
   `candle_transformers::models::qwen3` implementation. You do **not** need
   to hand-port the LLM half's attention/MLP/RoPE/KV-cache code — you need to
   construct it from OXR-1.0's `llm_config` block and load OXR's
   `llm.*`-prefixed weights into it. The part you *do* have to hand-port is
   the **vision tower**, because it is not a stock architecture (see below).

Why not alternatives? ONNX Runtime or `tract` would require exporting the
model to ONNX first (itself a nontrivial porting project, given the dynamic,
variable-resolution vision tower below), and `llama.cpp`/GGUF tooling targets
text-only LLM architectures, not this model's custom vision-language fusion.
Candle lets you stay in native safetensors + native Rust the whole way.

## What model are we actually porting?

Read OXR-1.0's `config.json` straight from Hugging Face and you'll find:

```json
{
  "architectures": ["OXR"],
  "llm_config": {
    "_name_or_path": "Qwen/Qwen3-0.6B-Base",
    "model_type": "qwen3",
    "hidden_size": 1024, "num_hidden_layers": 28,
    "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 128,
    "vocab_size": 151936
  },
  "vit_config": {
    "_name_or_path": "google/siglip2-so400m-patch16-512",
    "model_type": "siglip2_navit",
    "hidden_size": 1152, "num_hidden_layers": 27, "num_attention_heads": 16,
    "patch_size": 16, "image_size": 512, "hidden_stride": 2,
    "use_rope": true, "window_size": 112
  },
  "visual_vocab_size": 65536
}
```

In plain terms, OXR-1.0 is **three pieces glued together**:

1. **A text decoder**: a standard **Qwen3-0.6B** causal language model — the
   part that actually generates the Markdown/HTML/LaTeX/SMILES output,
   token by token, exactly like any other LLM you may have used `candle` or
   `llama.cpp` for.
2. **A vision tower**: a **SigLIP2-NaViT** encoder — "NaViT" means *Native
   Resolution ViT*: instead of always resizing every image to one fixed
   square and padding, it supports variable aspect ratios/resolutions by
   patchifying the image at a fixed `patch_size=16` and processing however
   many patches that image actually produces, with alternating
   locally-windowed and full self-attention (`window_size=112`,
   `hidden_stride=2` merges 2×2 patches together before the LLM ever sees
   them). This is **not** a stock architecture shipped by `candle-transformers`
   today — you will be porting this part's forward pass yourself, directly
   from `modeling_oxr.py`'s `Siglip2VisionTransformer`/`Siglip2Encoder`
   classes.
3. **A visual tokenizer/fusion layer** (the "Ovis-style" piece, named
   `OXRVisualTokenizer`/`OXREmbedding` in `modeling_oxr.py`): vision-tower
   output patches are projected through a small `Linear → LayerNorm → softmax`
   head into a **65,536-entry probability distribution** ("visual vocabulary",
   `visual_vocab_size`) — i.e. each image patch becomes a *soft, continuous*
   token over a fixed, learned vocabulary of "visual words" rather than a raw
   continuous embedding. Those probabilities are then matrix-multiplied
   against an embedding table (`OXREmbedding`, which doubles as an ordinary
   `nn.Embedding` for *discrete* indicator tokens) to get back a
   `hidden_size`-wide embedding vector per patch, in the **same embedding
   space the text decoder's token embeddings live in**. Those per-patch
   embedding vectors are then spliced directly into the text token
   embedding sequence, at the positions of special placeholder tokens,
   **before** the sequence is handed to the Qwen3 decoder. This is the
   mechanism that lets one single decoder "see" both the page image and the
   prompt text as one token stream — see
   [Model Port: Fusing Vision and Text](./model-port.md) for the exact
   splicing rule.

If you've ported a "standard" vision-language model before (e.g. LLaVA-style,
where a single CLIP-style encoder's pooled/patch output is linearly projected
straight into the LLM's embedding space), the one genuinely unusual piece
here is step 3's *soft visual vocabulary* — treat it as "one more linear
layer + softmax + embedding lookup" and it stops being mysterious.

## Why Clap

`clap`'s derive API (`#[derive(Parser)]`, `#[derive(Subcommand)]`) gives you
exactly the same shape of CLI that `oxr/cli/` builds with `typer` in Python —
one root command, subcommands (`parse`, `serve`), typed, validated options
with `--help` generated for free. It is the natural Rust counterpart to
`typer`, and there's no reason to hand-roll argument parsing when porting
a CLI entry point. See [The `clap` CLI: Local Parsing](./cli.md).

## Why Axum

`axum` is the natural Rust counterpart to FastAPI for this port: it's built
on the same `tokio` async runtime Candle's own async-friendly inference loop
can run on, it has first-class `multipart/form-data` support (needed for file
uploads, exactly like `oxr`'s `UploadFile`/`File(...)` in `routes.py`), and
its extractor-based handlers map cleanly onto FastAPI's dependency-injected
parameter style. See [The `axum` HTTP API](./http-api.md).

## Reading order for this chapter

1. [Crate Layout](./crate-layout.md) — how to organize the Rust project so it
   mirrors `oxr/`'s layered structure.
2. [Fetching the Model](./fetching-weights.md) — getting OXR-1.0's weights,
   tokenizer, and chat template from Hugging Face into Rust.
3. [Preprocessing](./preprocessing.md) — PDF/image bytes → the exact
   `pixel_values`/`grid_thw` tensors the vision tower expects.
4. [Model Port: Vision + Text + Fusion](./model-port.md) — porting the vision
   tower, reusing Qwen3, splicing the two together, and running generation.
5. [Postprocessing](./postprocessing.md) — turning raw generated text back
   into `Block`-shaped structured output, porting each Python
   `*_postprocess.py` module.
6. [The `clap` CLI](./cli.md) — the no-HTTP, local-file entry point.
7. [The `axum` HTTP API](./http-api.md) — the server-mode entry point.
