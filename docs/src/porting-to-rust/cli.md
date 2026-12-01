# The `clap` CLI: A Local, No-HTTP Entry Point

The user-facing goal here: `oxr-rs parse document.pdf --out ./out/` should
run the **entire** pipeline — rasterize, preprocess, infer, postprocess —
**in-process**, with no server, no port binding, no JSON-over-HTTP
round-trip. This is the direct Rust equivalent of calling
`process_document()` straight from a Python script instead of going through
`oxr serve` + an HTTP client.

## Why this is almost entirely "just clap," not new logic

Because [Crate Layout](./crate-layout.md) already put all the real work in
`oxr-pipeline` (which depends on neither `axum` nor `clap`), the CLI crate's
job is small and mechanical: parse arguments, call one pipeline function,
write the result to disk. If you find yourself writing non-trivial logic
*inside* `oxr-cli`, that's a sign it belongs in `oxr-pipeline` instead, so
`oxr-server` can share it too.

## Defining the CLI surface

```rust
// crates/oxr-cli/src/main.rs
use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "oxr-rs", version, about = "OXR document parser (Rust port)")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Parse a single document locally, no HTTP server involved.
    Parse {
        /// Path to a PDF or image file.
        input: std::path::PathBuf,
        /// Directory to write Markdown + JSON output into.
        #[arg(short, long, default_value = "./out")]
        out: std::path::PathBuf,
        /// Page rasterization DPI (mirrors `oxr`'s config.yaml `pdf.dpi`).
        #[arg(long, default_value_t = 150.0)]
        dpi: f32,
        /// Which Hugging Face repo to load weights from.
        #[arg(long, default_value = "SoMarkAI/OXR-1.0")]
        model_id: String,
    },
    /// Start the HTTP API (see ./http-api.md).
    Serve {
        #[arg(long, default_value_t = 8000)]
        port: u16,
        #[arg(long, default_value = "SoMarkAI/OXR-1.0")]
        model_id: String,
    },
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Command::Parse { input, out, dpi, model_id } => {
            parse_cmd::run(input, out, dpi, model_id).await
        }
        Command::Serve { port, model_id } => {
            serve_cmd::run(port, model_id).await
        }
    }
}
```

This mirrors `typer`'s structure in `oxr/cli/` almost field-for-field: one
root command, `clap`'s `#[derive(Subcommand)]` doing the same job as
`typer`'s `@app.command()` decorators, `#[arg(..., default_value = ...)]`
doing the same job as `typer`'s `Option[...] = Field(default=...)` pattern.
`--help` output, short/long flag aliasing, and type validation (`PathBuf`,
`u16`, `f32`) all come for free from the derive macros — there's nothing
here you'd want to hand-roll.

## The `parse` subcommand's body

```rust
// crates/oxr-cli/src/parse_cmd.rs
pub async fn run(
    input: PathBuf, out: PathBuf, dpi: f32, model_id: String,
) -> anyhow::Result<()> {
    std::fs::create_dir_all(&out)?;

    // Model loading is the expensive, one-time cost — load once per
    // process invocation, same as the Python CLI does on startup.
    let model = oxr_model::OxrModel::load(&model_id).await?;

    let bytes = std::fs::read(&input)?;
    let pages = oxr_preprocess::rasterize_document(&bytes, dpi)?;

    let mut document_markdown = String::new();
    for (page_index, page_image) in pages.iter().enumerate() {
        let blocks = oxr_pipeline::process_page(&model, page_image)?;
        for block in blocks {
            document_markdown.push_str(&block.to_markdown());
            document_markdown.push('\n');
        }
        eprintln!("processed page {page_index}");
    }

    std::fs::write(out.join("result.md"), &document_markdown)?;
    println!("wrote {}", out.join("result.md").display());
    Ok(())
}
```

Note what's conspicuously **absent** here: no `axum::Router`, no
`tokio::net::TcpListener`, no request/response JSON types at all. That
absence is the entire point of the "CLI as a simple entry point" requirement
— a developer who just wants `pdf in, Markdown out` on their own machine
never needs to think about ports, serialization, or concurrency; they get a
plain, synchronous-feeling (even though it's `async fn` under the hood for
`hf-hub`'s async downloads) function call chain.

Next: [The `axum` HTTP API](./http-api.md), where the *same*
`oxr_pipeline::process_page` call gets wrapped for concurrent, networked use.
