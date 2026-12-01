# Model Port: Vision Tower, Text Decoder, and Fusion

This is the heart of the port. Three sub-parts, in the order data actually
flows: the vision tower encodes image patches, the fusion step splices those
encoded patches into a token-embedding sequence, and the Qwen3 decoder
consumes that fused sequence to generate text.

## Part A — The vision tower (hand-port required)

**Why you can't reuse an off-the-shelf implementation:** `candle-transformers`
ships a standard SigLIP implementation, but OXR-1.0's vision tower is the
**NaViT variant** — windowed attention, 2D rotary position embeddings
(no learned absolute position table added at every layer, unlike stock
SigLIP), a patch-reordering "window index" step, and dynamic resolution via
`grid_thw`. None of that exists in the stock implementation. Budget real
time for this part; it's the one piece of this whole chapter without a
shortcut.

### A1. Patch embedding — a `Linear`, not a `Conv2d`

Because preprocessing (previous page) already flattened each patch into a
`channels * patch_size * patch_size`-wide row, the embedding step is one
matrix multiply, not a convolution:

```rust
pub struct VisionEmbeddings { proj: candle_nn::Linear }

impl VisionEmbeddings {
    pub fn forward(&self, patches: &Tensor) -> candle_core::Result<Tensor> {
        self.proj.forward(patches) // [n_patches, 3*16*16] -> [n_patches, 1152]
    }
}
```

Positional information is **not** a separate added embedding table here —
OXR-1.0's NaViT variant encodes position via rotary embeddings computed
directly from each patch's row/column in `grid_thw` (see A3), which is
exactly why variable resolution is possible: there's no fixed-size position
table to run out of.

### A2. Window reordering

Before running attention, patches are **reordered** so that patches
belonging to the same local attention window sit contiguously in memory —
this is what lets windowed attention run as a single batched operation
(`window_index` in `modeling_oxr.py`), rather than looping per-window.
Critically, the model alternates **windowed** attention layers with a small
set of **full-image** attention layers (`fullatt_block_indexes`); outputs
must be un-reordered (`reverse_indices`) back to original patch order once
before `post_layernorm`, and the reordering must be reversible exactly —
this is index-bookkeeping code, not numerically fuzzy code, so a unit test
asserting `patches[window_index][reverse_indices] == patches` is cheap
insurance.

### A3. 2D rotary embeddings + windowed/full self-attention

```rust
pub struct EncoderLayer {
    attn: Attention,        // candle_nn attention primitives, qkv + out proj
    mlp: Mlp,                // standard 2-layer MLP w/ GELU-ish activation
    norm1: candle_nn::LayerNorm,
    norm2: candle_nn::LayerNorm,
}

impl EncoderLayer {
    pub fn forward(&self, x: &Tensor, cu_seqlens: &[u32], pos_emb: (&Tensor, &Tensor))
        -> candle_core::Result<Tensor>
    {
        // `cu_seqlens` (cumulative sequence-length boundaries) tells
        // attention where one image's patches end and the next begins,
        // the same purpose `flash_attn_varlen_func` serves in the Python
        // code: this vision tower batches *variable-length* patch
        // sequences (different images → different patch counts) in one
        // call, instead of padding everything to the longest image like a
        // typical fixed-size batch would.
        let residual = x;
        let x = self.norm1.forward(x)?;
        let x = self.attn.forward_varlen(&x, cu_seqlens, pos_emb)?;
        let x = (x + residual)?;
        let residual = &x;
        let x = self.norm2.forward(&x)?;
        let x = self.mlp.forward(&x)?;
        x + residual
    }
}
```

**Why variable-length batching matters for a port:** candle doesn't ship
`flash_attn_varlen_func`. The pragmatic Rust equivalent (also what the
Python code itself falls back to when FlashAttention isn't available) is to
slice `x` into per-image chunks using `cu_seqlens`, run ordinary
`candle_nn::ops::softmax`-based scaled-dot-product attention on each chunk
independently, and concatenate the results back — simpler to port correctly
than a fused variable-length kernel, at some performance cost you can
optimize later once correctness is verified.

### A4. Patch merging + the visual-vocabulary head

After the encoder's last layer, groups of `hidden_stride**2` (= 4) adjacent
patches are concatenated and projected through
`Linear(1152 * 4, head_dim=65536-4) → LayerNorm → softmax` — this produces,
per merged patch-group, a probability distribution over a 65,532-entry
**visual vocabulary** (`visual_vocab_size` minus the 4 indicator-token slots
reserved at the end — see Part B). This softmax-over-a-vocabulary output is
the "Ovis-style" design mentioned in the overview: instead of a raw
continuous embedding per patch, the model commits to a *soft token* drawn
from a fixed, learned vocabulary, in the same embedding space the text
tokens live in.

```rust
pub struct VisualTokenizerHead { linear: candle_nn::Linear, norm: candle_nn::LayerNorm }

impl VisualTokenizerHead {
    pub fn forward(&self, merged_patches: &Tensor) -> candle_core::Result<Tensor> {
        let logits = self.norm.forward(&self.linear.forward(merged_patches)?)?;
        candle_nn::ops::softmax(&logits, candle_core::D::Minus1)
    }
}
```

## Part B — Fusing Vision and Text

This is the splicing step (`merge_multimodal` in `modeling_oxr.py`), and the
whole reason the chat template renders a plain `<image>` string instead of
anything fancier: the prompt-construction step doesn't need to know image
sizes at all — the **splice** step is where that happens.

1. Tokenize the rendered prompt. Every literal `<image>` substring becomes
   one special placeholder token, `IMAGE_PLACEHOLDER_ID = -200` — a
   deliberately **invalid, negative token ID** that can never collide with a
   real vocabulary entry (`vocab_size = 151936`, all non-negative).
2. **Expand** that single placeholder into a *run* of tokens sized to match
   how many merged patch-groups that image actually produced:
   `[indicator_begin_id, VISUAL_ATOM_ID, VISUAL_ATOM_ID, ..., indicator_end_id]`
   — one `VISUAL_ATOM_ID` (`-300`) per merged patch group, bracketed by two
   of the four reserved `INDICATOR_IDS` (`-301..-304`) that mark "a visual
   span starts/ends here" for the decoder.
3. Compute ordinary token embeddings for every *non-negative* ID via the
   LLM's normal embedding table (negative IDs are temporarily masked to `0`
   so the embedding lookup doesn't fault on them — they get overwritten in
   the next step anyway).
4. **Overwrite**: everywhere the id sequence equals `VISUAL_ATOM_ID`, replace
   that row of the embedding matrix with the visual tokenizer's softmax
   output, matrix-multiplied against the shared `vte` embedding table
   (`OXREmbedding.forward` does exactly this matmul for float/soft inputs,
   vs. a normal lookup for integer/discrete inputs — that's the entire
   reason `OXREmbedding` overrides `forward` instead of being a plain
   `nn.Embedding`). Everywhere it equals one of the four `INDICATOR_IDS`,
   replace it with that indicator's own *learned, discrete* embedding row.

```rust
pub fn merge_multimodal(
    input_ids: &[i64],             // may contain negative sentinel IDs
    text_embed: impl Fn(&[i64]) -> candle_core::Result<Tensor>,
    visual_soft_tokens: &Tensor,   // [n_merged_patches, visual_vocab_size]
    vte_weight: &Tensor,           // [visual_vocab_size, hidden_size]
) -> candle_core::Result<Tensor> {
    let masked: Vec<i64> = input_ids.iter().map(|&id| if id < 0 { 0 } else { id }).collect();
    let mut embeds = text_embed(&masked)?; // [seq_len, hidden_size]

    // Indicator tokens: discrete lookup into the same `vte` table at
    // fixed, reserved rows (visual_vocab_size - 4 .. visual_vocab_size).
    // Visual atoms: soft lookup = visual_soft_tokens.matmul(vte_weight),
    // written row-by-row into every `VISUAL_ATOM_ID` position in order.
    // (Row assignment uses plain Tensor::slice_assign / index_select —
    // omitted here; see the overview's scope note on illustrative code.)
    Ok(embeds)
}
```

**Why this matters conceptually, for someone who's never ported a VLM
before:** the LLM never receives "an image" as a distinct modality at the
tensor-type level. By the time it runs, there is just *one* sequence of
`hidden_size`-wide embedding vectors — some rows came from a text token
lookup, some rows came from the vision tower via a softmax+matmul instead of
a lookup. The decoder's attention layers treat them identically. This is
the general pattern behind essentially every modern VLM (LLaVA, Qwen-VL,
Ovis, and OXR here) — only the *how do we produce that row* step differs
between architectures.

## Part C — The text decoder: reuse Qwen3 as-is

With the fused embedding sequence built, generation is now an **ordinary
LLM decode loop** — nothing OXR-specific remains. Construct
`candle_transformers::models::qwen3::Model` directly from OXR's
`llm_config` block (`hidden_size: 1024`, `num_hidden_layers: 28`,
`num_attention_heads: 16`, `num_key_value_heads: 8`, `head_dim: 128`,
`rope_theta: 1e6`), load the `llm.*`-prefixed weights into it via
`VarBuilder::pp("llm")`, and drive it the same way any `candle` LLM example
does: feed `inputs_embeds` instead of `input_ids` for the first forward pass
(there is a `forward_embeds`-shaped entry point for exactly this in
candle-transformers' Qwen/Qwen-family models — passing pre-computed
embeddings rather than token ids is the standard way to support this kind of
externally-fused multimodal input), then continue with ordinary
KV-cached autoregressive decoding, same as for a text-only model:

```rust
pub fn generate(
    model: &mut Qwen3Model,
    fused_embeds: &Tensor,     // from merge_multimodal, first forward only
    tokenizer: &Tokenizer,
    eos_token_id: u32,
    max_new_tokens: usize,
) -> anyhow::Result<String> {
    let mut logits_processor = candle_transformers::generation::LogitsProcessor::new(
        /* seed */ 42, /* temperature */ Some(0.0), /* top_p */ None,
    ); // OXR's generation_config.json defaults to greedy decoding for parsing tasks
    let mut generated = vec![];
    let mut next_embeds = fused_embeds.clone();

    for _ in 0..max_new_tokens {
        let logits = model.forward_embeds(&next_embeds, generated.len())?;
        let next_token = logits_processor.sample(&logits)?;
        if next_token == eos_token_id { break; }
        generated.push(next_token);
        next_embeds = model.embed_tokens(&Tensor::new(&[next_token], model.device())?)?;
    }

    Ok(tokenizer.decode(&generated, true)?)
}
```

**Why greedy/temperature-0 by default:** document parsing wants
*deterministic, reproducible* transcription, not creative variation — check
OXR-1.0's `generation_config.json` to confirm the shipped defaults before
hardcoding this, but expect low/zero temperature, since this is an
extraction task, not open-ended chat.

Next: [Postprocessing](./postprocessing.md), where this raw generated string
turns back into a structured `Block`.
