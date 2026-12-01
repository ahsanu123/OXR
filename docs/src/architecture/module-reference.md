# Module-by-Module Reference

A flat index of the `oxr/` package, for quick lookup. See
[Project Structure Map](../project-structure.md) for the same information
organized as a directory tree, and the preceding architecture pages for how
these modules interact at runtime.

## `oxr/cli/`

- **`main.py`** — Typer app; registers `serve` as the only subcommand.
- **`cmd_serve.py`** — `oxr serve` implementation: merges YAML config + CLI
  flags, rejects legacy option names, validates the result, mirrors it into
  `os.environ`, and starts `uvicorn`.

## `oxr/config/`

- **`settings.py`** — `Settings` (root, `pydantic-settings` `BaseSettings`)
  containing `ServerConfig`, `LayoutAnalyzeModelConfig`, `OXRModelConfig`,
  `PipelineConfig`. See [Configuration Reference](../running/configuration.md).

## `oxr/model/`

- **`client.py`** — `OXRModelClient` (singleton: `model_client`). Wraps an
  `openai.AsyncOpenAI` client pointed at the OXR vLLM service. One method per
  recognition task (`recognize_text`, `recognize_table`, `recognize_formula`,
  `recognize_code`, `recognize_chemical_structure`, `recognize_whole_page`,
  `analyze_layout`) plus `request_reading_order`. Owns the shared
  `asyncio.Semaphore` returned by `get_request_semaphore()`.
- **`layout_client.py`** — `LayoutAnalyzeClient` (singleton: `layout_client`).
  Encodes images and posts batches to the D-FINE layout service.
- **`prompts.py`** — the literal prompt text/templates sent to the OXR model
  for each task, including `build_reading_order_prompt(...)`.

## `oxr/pipeline/`

- **`orchestrator.py`** — `process_document` / `process_decoded_document` /
  `_process_decoded_document`: the top-level pipeline, phase by phase. See
  [Anatomy of a Parse Request](./request-lifecycle.md).
- **`models.py`** — `Block`, `BlockType`, `ContentFormat`: the core data
  model every other pipeline module consumes/produces.
- **`layout.py`** — `analyze_layouts`: batches pages to the Layout Analysis
  service, with per-batch retry and concurrency limiting.
- **`reading_order.py`** — `resolve_reading_orders`: asks the OXR model for
  each page's block permutation, with parsing, repair (missing 1-2 IDs), and
  XY-Cut++ fallback for persistently invalid output.
- **`xycut_order.py`** — `xycut_plus_order`: a deterministic, non-ML
  geometry-based reading-order algorithm, used as reading-order's fallback/
  repair reference, not as the primary method.
- **`recognition.py`** — `recognize_block` / `recognize_pages`: per-block
  model dispatch, retries, length-limit recovery, table-image-placeholder
  orchestration. See [The Recognition Pipeline](./pipeline-stages.md).
- **`assembler.py`** — `assemble_markdown`: joins all pages' Markdown.
- **`concurrency.py`** — `gather_cancel_on_error`: `asyncio.gather` that
  cancels siblings on first failure instead of waiting for all of them.
- **`errors.py`** — `PipelineError`, `get_public_error_message`,
  `get_error_status_code`, `format_error_message`: the only error vocabulary
  the pipeline uses; `server/routes.py` is responsible for translating these
  into HTTP responses.
- **`image_assets.py`** — `ImageAssets`/`image_assets`: a `contextvars`-based
  (i.e. async-task-local) registry for where to save extracted
  picture/table-image files and what URL prefix to give them, set per-request
  by `process_decoded_document`.
- **`postprocess/`** — see [The Recognition Pipeline](./pipeline-stages.md#post-processing--de-duplication)
  for the de-duplication passes, and the table above for which module does
  what. `layout_postprocess.py` additionally parses the raw Layout Analysis
  HTTP response into `Block`s (score/NMS thresholding).
- **`_vendor/`** — `xycut_plus_plus.py`, a vendored third-party reading-order
  algorithm implementation that `xycut_order.py` builds on. Treat as
  external code; don't modify it to fix an OXR-specific bug — wrap/adapt it
  in `xycut_order.py` instead.

## `oxr/server/`

- **`app.py`** — FastAPI app construction, `lifespan` (startup validates
  config and creates the task store; shutdown closes the demo and model
  HTTP clients), mounts the `/demo` static UI and both routers.
- **`routes.py`** — `/v1/parse/sync`, `/v1/parse/async`,
  `/v1/parse/async_check`: request validation helpers (`_parse_*`), and the
  background-task wrapper `process_task_background` used by the async
  endpoint. See [Anatomy of a Parse Request](./request-lifecycle.md).
- **`schemas.py`** — pydantic response models
  (`SyncParseResponse`/`AsyncSubmitResponse`/`AsyncQueryResponse` and their
  nested `*Data` models) defining the exact JSON shape returned to clients.
- **`queue/memory_store.py`** — `MemoryTaskStore`: an in-process-memory,
  `asyncio.Lock`-guarded dict mapping `task_id` → status/result, backing
  `/parse/async` + `/parse/async_check`. This is why `--workers` must stay at
  `1` (see [Configuration Reference](../running/configuration.md)).
- **`demo_api.py` / `demo_store.py` / `demo/`** — the bundled `/demo` web UI's
  own backend endpoints and static assets; separate from the main `/v1/parse/*`
  API surface, used for interactive exploration (original/Markdown/JSON/
  bounding-box/reading-order views) in a browser.

## `oxr/utils/`

- **`pdf.py`** — `pdf_to_images`: rasterizes a PDF's pages into page images
  (via the `sopdf` dependency).
- **`image.py`** — `crop_image`, `resize_image`, and other small OpenCV
  helpers used by recognition/post-processing.
- **`table.py`** — table-content string helpers (e.g.
  `strip_table_code_fence`) shared by table recognition/post-processing.
