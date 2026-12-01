# Fetching the Model: Weights, Tokenizer, and Chat Template

A Python/Transformers user takes this step for granted —
`AutoModelForCausalLM.from_pretrained("SoMarkAI/OXR-1.0")` quietly downloads
and caches everything. In Rust, you do each piece explicitly. This is not
extra complexity for its own sake — it's useful, because it forces you to
know *exactly* which files matter and what's inside each one, which you'll
need for the model-port chapter anyway.

## What's actually in the Hugging Face repo

Fetching the file listing for `SoMarkAI/OXR-1.0` shows the files that matter
for a port:

| File | What it's for |
|---|---|
| `config.json` | `OXRConfig`: nests `llm_config` (Qwen3) and `vit_config` (SigLIP2-NaViT), plus `visual_vocab_size` |
| `*.safetensors` + `model.safetensors.index.json` | the actual weights, sharded |
| `preprocessor_config.json` | SigLIP-style image normalization parameters |
| `tokenizer.json`, `tokenizer_config.json`, `added_tokens.json`, `merges.txt` | the Qwen3 BPE tokenizer + OXR's extra special tokens |
| `chat_template.jinja` | the exact prompt-formatting template |
| `generation_config.json` | default sampling parameters (temperature, etc.) |
| `modeling_oxr.py`, `configuration_oxr.py` | the *reference* you port against — not something you run, but something you keep open in a split pane the entire time |

## Step 1 — Download with `hf-hub`

`hf-hub` is the Rust equivalent of `huggingface_hub`'s `snapshot_download`.
It gives you local file paths after downloading (and caches them under
`~/.cache/huggingface`, same cache directory Python tooling uses, so if you
already ran the Python OXR server once, these files may already be local):

```rust
use hf_hub::api::tokio::Api;

pub async fn fetch_oxr_files() -> anyhow::Result<OxrModelFiles> {
    let api = Api::new()?;
    let repo = api.model("SoMarkAI/OXR-1.0".to_string());

    Ok(OxrModelFiles {
        config: repo.get("config.json").await?,
        preprocessor_config: repo.get("preprocessor_config.json").await?,
        tokenizer: repo.get("tokenizer.json").await?,
        chat_template: repo.get("chat_template.jinja").await?,
        generation_config: repo.get("generation_config.json").await?,
        // The index tells you how many shards exist and which tensor
        // lives in which shard — mirror safetensors' own sharding logic.
        weights_index: repo.get("model.safetensors.index.json").await?,
        // In practice: parse the index, then `repo.get()` each shard.
    })
}
```

**Why `hf-hub` instead of hand-rolled `reqwest` calls?** It already knows the
Hugging Face resolve-URL conventions, ETags, and resumable downloads — the
same reasons `huggingface_hub` exists in Python instead of everyone writing
raw HTTP downloads.

## Step 2 — Load weights with `VarBuilder`

Once shards are on disk, `candle_nn::VarBuilder::from_mmaped_safetensors`
gives you the Rust equivalent of PyTorch's `state_dict`-driven module
construction — you build each submodule by asking the `VarBuilder` for a
*named, prefixed* slice of the loaded tensors, and it errors loudly if a
name or shape doesn't match what you asked for (which is exactly the
feedback loop you want while porting):

```rust
use candle_core::{DType, Device};
use candle_nn::VarBuilder;

let device = Device::cuda_if_available(0)?; // falls back to Cpu
let vb = unsafe {
    VarBuilder::from_mmaped_safetensors(&shard_paths, DType::BF16, &device)?
};

// Every weight in modeling_oxr.py's state_dict is prefixed by its
// submodule path, e.g. "llm.model.layers.0.self_attn.q_proj.weight",
// "visual_tokenizer.vit.vision_model.encoder.layers.0...",
// "visual_tokenizer.head.0.weight", "vte.weight".
// VarBuilder::pp("llm") gives you the equivalent of model["llm"] in
// PyTorch — a view scoped to that prefix.
let llm_vb = vb.pp("llm");
let vit_vb = vb.pp("visual_tokenizer").pp("vit");
let vte_vb = vb.pp("vte");
```

**Tip for debugging weight names:** before writing any model code, dump the
real tensor names once (`python -c "from safetensors import safe_open; ..."`
or `safetensors.safe_open(path).keys()`) and keep that list next to your
Rust module — matching prefixes *exactly* is 90% of what makes a weight-load
port work on the first try instead of silently loading zeros/garbage into a
mis-named tensor (Candle's `VarBuilder` will error on a missing name, but it
can't catch a *wrong but present* name resolving to the wrong tensor).

## Step 3 — Tokenizer and chat template

Use the `tokenizers` crate (the same Rust library backing 🤗 `tokenizers` in
Python) loaded straight from `tokenizer.json` — no re-implementation needed,
BPE merges and all:

```rust
use tokenizers::Tokenizer;
let tokenizer = Tokenizer::from_file(&files.tokenizer)?;
```

The chat template itself (`chat_template.jinja`) is this, verified from the
actual repo:

```jinja
{%- for message in messages -%}
{{- '<|im_start|>' + message['role'] + '\n' -}}
{%- if message['content'] is string -%}
{{- message['content'] -}}
{%- else -%}
{%- for content in message['content'] -%}
{%- if content['type'] == 'image_url' or content['type'] == 'image' -%}
{{- '<image>' -}}
{%- elif content['type'] == 'text' -%}
{{- content['text'] -}}
{%- endif -%}
{%- endfor -%}
{%- endif -%}
{{- '<|im_end|>\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}
{{- '<|im_start|>assistant\n' -}}
{%- endif -%}
```

This is Qwen's standard ChatML format (`<|im_start|>role\n...<|im_end|>`)
with exactly one OXR-specific rule: any `image`/`image_url` content block is
replaced by the literal string `<image>`. You do **not** need a general
Jinja engine for this — it's simple enough to reproduce directly as a small
Rust function (though `minijinja` is a fine drop-in if you'd rather
interpret the template file as-is and stay robust to future template
changes):

```rust
pub fn render_chat_prompt(role_text_pairs: &[(&str, Vec<ContentPart>)]) -> String {
    let mut out = String::new();
    for (role, parts) in role_text_pairs {
        out.push_str(&format!("<|im_start|>{role}\n"));
        for part in parts {
            match part {
                ContentPart::Text(t) => out.push_str(t),
                ContentPart::Image => out.push_str("<image>"),
            }
        }
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    out
}
```

This `<image>` literal text is then tokenized and **replaced by a run of
placeholder token IDs** before being embedded — that splicing step is the
subject of [Model Port: Fusing Vision and Text](./model-port.md#fusing-vision-and-text).

Next: [Preprocessing](./preprocessing.md).
