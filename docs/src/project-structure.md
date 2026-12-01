# Project Structure Map

This page is a guided tour of the top-level layout, answering "what is this
folder/file for, and would I recognize it from a .NET/Rust project?"

```text
OXR/
├── pyproject.toml        # the ONE project manifest (like .csproj / Cargo.toml)
├── config.example.yaml   # sample runtime config — copy to config.yaml
├── oxr/                  # the main Python package: the document-parsing server
├── services/
│   ├── layout_analyze/   # separate Python project: the Layout Analysis model service
│   └── oxr/start_vllm.sh # script that launches the OXR model via vLLM
├── docker/                # Dockerfile + entrypoint for the "all-in-one" image
├── tests/                 # pytest test suite for the oxr/ package
├── docs/                  # FAQ, benchmark write-up, and this book
└── assets/                # static images used by the README
```

## `pyproject.toml` — the project manifest

This is the single source of truth for the `oxr` package: its name, Python
version requirement, runtime dependencies, and the console-script entry point
(`oxr = "oxr.cli.main:app"`, which is what makes the `oxr` command available
after installation). It plays the role your `.csproj`/`Cargo.toml` plays, but
for the whole repository rather than one module — there's no per-folder
manifest inside `oxr/`.

```toml
[project.scripts]
oxr = "oxr.cli.main:app"

[tool.setuptools.packages.find]
include = ["oxr*"]
```

`services/layout_analyze` is a **separate, self-contained** Python project
(it has its own `requirements.txt`, not folded into the root
`pyproject.toml`) because it ships a different ML stack (PyTorch) and is
meant to be run as an independent service, possibly on different hardware.

## `oxr/` — the main package

This is the orchestration server: the FastAPI app, the CLI, the pipeline that
calls out to the two model services, and all the post-processing logic. Every
sub-package maps to one responsibility:

```text
oxr/
├── cli/           # `oxr serve ...` command-line entry point (Typer)
│   ├── main.py        # registers subcommands
│   └── cmd_serve.py   # the `serve` subcommand: parses options, starts uvicorn
├── config/
│   └── settings.py    # Settings / ServerConfig / *ModelConfig (pydantic-settings)
├── model/
│   ├── client.py       # OXRModelClient — talks to the OXR model's OpenAI-compatible API
│   ├── layout_client.py# LayoutAnalyzeClient — talks to the D-FINE layout service
│   └── prompts.py      # prompt templates sent to the OXR model
├── pipeline/
│   ├── orchestrator.py # process_document(...) — the main end-to-end pipeline
│   ├── layout.py        # Phase 1: layout analysis (calls model/layout_client.py)
│   ├── reading_order.py # Phase 2a: reading order resolution
│   ├── recognition.py   # Phase 2b: per-block content recognition
│   ├── assembler.py      # Phase 3: stitch recognized blocks into Markdown
│   ├── models.py          # Block, BlockType, ContentFormat — the core data model
│   ├── errors.py           # PipelineError and user-facing error message helpers
│   ├── concurrency.py       # gather_cancel_on_error(...) asyncio helper
│   ├── image_assets.py        # saves extracted picture/table-image assets to disk
│   ├── xycut_order.py          # XY-Cut++ fallback reading-order algorithm
│   ├── postprocess/               # per-block-type cleanup & dedupe logic (see below)
│   └── _vendor/                    # vendored third-party algorithm code
├── server/
│   ├── app.py          # FastAPI app construction + lifespan (startup/shutdown)
│   ├── routes.py         # /v1/parse/sync, /v1/parse/async, /v1/parse/async_check
│   ├── schemas.py          # pydantic response models for the HTTP API
│   ├── queue/memory_store.py # in-process async task store for the async API
│   ├── demo_api.py, demo_store.py # the /demo visual demo's own endpoints
│   └── demo/                       # the bundled demo web UI (static HTML/JS)
└── utils/
    ├── pdf.py     # pdf_to_images(...)
    ├── image.py   # crop/resize helpers
    └── table.py   # table-related image helpers
```

A few things worth calling out explicitly:

- **`pipeline/postprocess/`** holds one module per concern, not per block
  type only — e.g. `overlap_dedupe.py` and `full_overlap_dedupe.py` remove
  duplicate/overlapping regions, `table_images.py` restores pictures nested
  inside tables, and `*_postprocess.py` files (`table_postprocess.py`,
  `formula_postprocess.py`, ...) convert one block's raw model output into
  its final content string. See
  [The Recognition Pipeline](./architecture/pipeline-stages.md) for how these
  are chained together.
- **`model/` vs `pipeline/`**: `model/` only knows how to make an HTTP
  request to an external model service and parse its response. `pipeline/`
  contains the business logic of *when* and *why* to call them, and what to
  do with multiple blocks/pages at once. This separation is why
  `recognition.py` and `layout.py` both import from `model/` rather than
  constructing HTTP requests themselves.
- **`server/` vs `pipeline/`**: `server/` is the HTTP-facing layer (request
  parsing/validation, FastAPI routing, response shaping). `pipeline/` has no
  knowledge of FastAPI or HTTP status codes — `routes.py` is the only place
  that translates a `PipelineError` into an HTTP response.

## `services/layout_analyze/` — the Layout Analysis model service

A separate FastAPI service (`dfine_la/api.py`) wrapping a D-FINE-based object
detection model (`dfine_la/runtime.py`) in PyTorch. It is OXR's **pluggable**
piece: the main `oxr` server only needs this service to accept images and
return a list of typed bounding boxes (see `oxr/model/layout_client.py`), so
it can be swapped for a different layout model without touching `oxr/`.

## `docker/` — the all-in-one container image

`Dockerfile.allinone` builds a single image that runs all three services
(layout analysis, OXR model via vLLM, and the `oxr` HTTP server) together,
using `allinone_entrypoint.py` to start and supervise them. This is the
quickest path to "just run the thing" — see
[Run It Locally, Step by Step](./running/running-locally.md).

## `tests/`

Plain [pytest](https://docs.pytest.org/) tests, mirroring the `oxr/` package
by topic rather than by 1:1 file (e.g. `test_layout_pipeline.py`,
`test_reading_order.py`, `test_table_postprocess.py`). See
[Tests & How to Read Them](./appendix/testing.md).

## `docs/`

Hand-maintained human documentation: `FAQ.md` / `FAQ_CN.md` (English/Chinese
FAQ, linked from the README), `benchmark.md` (accuracy/speed numbers), and
this `mdBook` (`book.toml` + `src/`) that you're reading now.

## Where to go next

[Running the Project](./running/prerequisites.md) walks through starting the
three services; [Architecture](./architecture/overview.md) walks through what
happens to a document once it's submitted.
