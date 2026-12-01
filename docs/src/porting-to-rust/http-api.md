# The `axum` HTTP API: Serving the Same Pipeline Over HTTP

`oxr-rs serve` wraps exactly the same `oxr_pipeline::process_page` call the
CLI uses — the only new concerns `axum` introduces are: holding one loaded
model in memory across many requests, accepting file uploads, and returning
JSON. Nothing about the model, preprocessing, or postprocessing changes.

## Shared state: load the model once, serve many requests

A candle model (weights + device handle) is exactly the kind of expensive,
load-once resource `axum`'s `State` extractor exists for — the direct
equivalent of a FastAPI app's startup-time singleton:

```rust
// crates/oxr-server/src/state.rs
#[derive(Clone)]
pub struct AppState {
    pub model: std::sync::Arc<oxr_model::OxrModel>,
}
```

Candle's `Device`/`Tensor` types aren't `Send`-friendly for true parallel
GPU execution inside one process, so a pragmatic first port serializes
inference through a single `tokio::sync::Mutex` around the model, trading
some request-level parallelism for correctness — you can later move to a
request queue + worker-task pattern (a single background task owns the
model and receives work over an `mpsc` channel) once correctness is
verified and you want concurrent GPU utilization.

```rust
#[derive(Clone)]
pub struct AppState {
    pub model: std::sync::Arc<tokio::sync::Mutex<oxr_model::OxrModel>>,
}
```

## Building the router

```rust
// crates/oxr-server/src/routes.rs
use axum::{extract::{State, Multipart}, routing::post, Json, Router};

pub fn build_router(state: AppState) -> Router {
    Router::new()
        .route("/v1/parse/sync", post(parse_sync))
        .with_state(state)
}

#[derive(serde::Serialize)]
struct ParseResponse {
    markdown: String,
}

async fn parse_sync(
    State(state): State<AppState>,
    mut multipart: Multipart,
) -> Result<Json<ParseResponse>, (axum::http::StatusCode, String)> {
    // Pull the uploaded file out of the multipart body — the direct
    // equivalent of FastAPI's `file: UploadFile = File(...)` parameter.
    let mut file_bytes = None;
    while let Some(field) = multipart.next_field().await.map_err(bad_request)? {
        if field.name() == Some("file") {
            file_bytes = Some(field.bytes().await.map_err(bad_request)?);
        }
    }
    let bytes = file_bytes.ok_or_else(|| bad_request("missing `file` field"))?;

    let pages = oxr_preprocess::rasterize_document(&bytes, 150.0)
        .map_err(internal_error)?;

    let model = state.model.lock().await;
    let mut markdown = String::new();
    for page in &pages {
        let blocks = oxr_pipeline::process_page(&model, page).map_err(internal_error)?;
        for block in blocks {
            markdown.push_str(&block.to_markdown());
        }
    }

    Ok(Json(ParseResponse { markdown }))
}

fn bad_request(e: impl std::fmt::Display) -> (axum::http::StatusCode, String) {
    (axum::http::StatusCode::BAD_REQUEST, e.to_string())
}
fn internal_error(e: impl std::fmt::Display) -> (axum::http::StatusCode, String) {
    (axum::http::StatusCode::INTERNAL_SERVER_ERROR, e.to_string())
}
```

This mirrors `oxr/server/routes.py`'s `/v1/parse/sync` handler shape closely:
accept a multipart file upload, run it through the pipeline synchronously,
return a JSON body. If you later want to mirror OXR's **async** job
endpoints too (`/v1/parse/async` + a poll/check endpoint — see
[Anatomy of a Parse Request](../architecture/request-lifecycle.md)), the
natural Rust shape is: spawn the pipeline call on `tokio::spawn`, hand the
client back a job ID immediately, and store results in a shared
`DashMap<JobId, JobStatus>` that a `/v1/parse/async_check/:id` route reads
from — the same "kick off work, poll for it later" pattern, just backed by
a `tokio` task instead of Python's async event loop.

## Wiring `serve` into the CLI

```rust
// crates/oxr-cli/src/serve_cmd.rs
pub async fn run(port: u16, model_id: String) -> anyhow::Result<()> {
    let model = oxr_model::OxrModel::load(&model_id).await?;
    let state = AppState { model: std::sync::Arc::new(tokio::sync::Mutex::new(model)) };
    let router = oxr_server::routes::build_router(state);

    let listener = tokio::net::TcpListener::bind(("0.0.0.0", port)).await?;
    println!("oxr-rs listening on :{port}");
    axum::serve(listener, router).await?;
    Ok(())
}
```

Note that `Command::Parse` (previous page) and `Command::Serve` (here) both
start with the exact same `oxr_model::OxrModel::load(&model_id).await?`
call and both eventually call into `oxr_pipeline::process_page` — the only
difference is what wraps that call: a direct function call and a file write
for `parse`, versus an HTTP handler and a JSON response for `serve`. That
shared core is the entire payoff of the [crate layout](./crate-layout.md)
chosen at the start of this chapter.

## What you've actually built, end to end

Pulling every page of this chapter together, one request/invocation now
flows:

```text
PDF/image bytes
  │  (pdfium-render)                              preprocessing.md §1
  ▼
RGB page image
  │  (smart_resize + SigLIP normalize + patchify)  preprocessing.md §2
  ▼
pixel_values + grid_thw tensors
  │  (hand-ported Siglip2-NaViT encoder)           model-port.md §A
  ▼
soft visual tokens  →  vte matmul  →  visual embeddings
  │  (splice into token embedding sequence)        model-port.md §B
  ▼
fused embedding sequence
  │  (candle-transformers Qwen3, KV-cached decode) model-port.md §C
  ▼
raw generated text (per block/prompt)
  │  (regex / html5ever postprocessors)            postprocessing.md
  ▼
structured Block  →  Markdown / JSON
  │
  ├─ clap `parse` subcommand → written to disk, no HTTP          cli.md
  └─ axum `serve` subcommand → returned as a JSON HTTP response  http-api.md
```

That's the whole port, why each piece exists, and where the genuinely hard
work is concentrated (the vision tower in `model-port.md`, and the patch
transpose in `preprocessing.md`) versus where you can lean on existing
crates and patterns (the LLM decoder, the CLI, and the HTTP layer).
