# Crate Layout: Mirroring `oxr/`'s Structure in Rust

Before writing any model code, set up the project so it mirrors the
same three-layer separation the Python package already uses (see
[Project Structure](../project-structure.md) and
[System Overview](../architecture/overview.md)): **server** (HTTP-only
concerns) → **pipeline** (orchestration, no HTTP knowledge) → **model**
(the actual inference). Keeping these layers separate in Rust is what lets
`parse` (clap) and `serve` (axum) both call the exact same pipeline code.

## Why a workspace, not one crate

Use a Cargo **workspace** with small, single-purpose crates instead of one
giant crate. This mirrors `oxr/`'s Python subpackages (`model/`, `pipeline/`,
`server/`, `utils/`) and — more importantly for a model port — lets the
vision-tower/LLM code compile and have unit tests written against it
*without* pulling in `axum` or `clap` at all, the same way `oxr/model/` has
zero FastAPI imports in it today.

```text
oxr-rs/
├── Cargo.toml                 # [workspace] members = [...]
├── crates/
│   ├── oxr-model/             # candle: weights, tensors, forward pass, generation
│   │   ├── src/
│   │   │   ├── config.rs      # OXRConfig/LlmConfig/VitConfig  <- oxr/model/config.py analog
│   │   │   ├── vision.rs      # Siglip2NaViT port
│   │   │   ├── text.rs        # thin wrapper around candle_transformers::models::qwen3
│   │   │   ├── fusion.rs      # placeholder splicing (merge_multimodal)
│   │   │   ├── tokenizer.rs   # chat template + special token handling
│   │   │   └── generate.rs    # sampling loop
│   │   └── Cargo.toml
│   ├── oxr-preprocess/        # PDF rasterization + image normalization
│   │   └── src/{pdf.rs, image.rs}   <- oxr/utils/pdf.py, oxr/utils/image.py analogs
│   ├── oxr-postprocess/       # per-BlockType text -> structured output
│   │   └── src/{text.rs, table.rs, formula.rs, code.rs, chemical.rs, layout.rs}
│   ├── oxr-pipeline/          # orchestrates preprocess -> model -> postprocess
│   │   └── src/lib.rs         # `process_document()` analog, no HTTP/CLI imports
│   ├── oxr-server/            # axum routes, request/response DTOs
│   │   └── src/{routes.rs, state.rs}
│   └── oxr-cli/               # the actual `main.rs` + clap subcommands
│       └── src/{main.rs, parse_cmd.rs, serve_cmd.rs}
```

The dependency direction is strict and one-way, exactly like the Python
layering:

```text
oxr-cli  ──>  oxr-server ──┐
   │                       ├──>  oxr-pipeline  ──>  oxr-model
   └──────────────────────┘            └────────>  oxr-preprocess
                                        └────────>  oxr-postprocess
```

`oxr-model`, `oxr-preprocess`, and `oxr-postprocess` never depend on `axum`
or `clap`. `oxr-pipeline` never depends on `axum` or `clap` either — it's the
Rust analog of `oxr/pipeline/`'s rule that orchestration code "doesn't know
about HTTP." Only `oxr-server` and `oxr-cli` know about their respective
frameworks.

## Core workspace dependencies

```toml
# Cargo.toml (workspace root)
[workspace]
members = ["crates/*"]
resolver = "2"

[workspace.dependencies]
candle-core = "0.8"
candle-nn = "0.8"
candle-transformers = "0.8"
tokenizers = "0.20"
hf-hub = { version = "0.3", features = ["tokio"] }
safetensors = "0.4"
image = "0.25"
pdfium-render = "0.8"     # PDF rasterization (see preprocessing.md)
regex = "1"
clap = { version = "4", features = ["derive"] }
axum = { version = "0.7", features = ["multipart"] }
tokio = { version = "1", features = ["full"] }
serde = { version = "1", features = ["derive"] }
serde_json = "1"
anyhow = "1"
```

This list already tells you most of the "why" for each crate choice covered
in the rest of this chapter: `hf-hub` + `safetensors` for weights,
`tokenizers` for the real Qwen3 BPE tokenizer and chat template handling,
`pdfium-render` + `image` for the two preprocessing stages, `regex` for
porting the Python postprocessors, and `clap`/`axum` for the two entry
points.

Next: [Fetching the Model](./fetching-weights.md).
