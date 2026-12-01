# System Overview

## The three services, revisited

As introduced in [Prerequisites & Services](../running/prerequisites.md), OXR
is split into three processes. From the `oxr/` package's point of view, two
of them are just HTTP APIs it calls:

```text
                 multipart/form-data POST                 JSON (OpenAI-compatible)
  client ───────────────────────────► OXR server ───────────────────────────► OXR model
                                       (oxr/)        ◄───────────────────────  (vLLM, :8080)
                                          │
                                          │  multipart POST /inference
                                          ▼
                                 Layout Analysis model
                                     (D-FINE, :8081)
```

- `oxr/model/layout_client.py` — `LayoutAnalyzeClient`, the HTTP client for
  the Layout Analysis service.
- `oxr/model/client.py` — `OXRModelClient`, the HTTP client (an
  `openai.AsyncOpenAI` wrapper) for the OXR model.

Both clients are instantiated once per process as module-level singletons
(`layout_client`, `model_client`) and reused across requests — see
[Module-by-Module Reference](./module-reference.md).

## The `oxr/` package's three layers

Inside the `oxr` server itself, there are three layers, each with a single
clear responsibility:

1. **`server/`** — FastAPI routing, request parsing/validation, response
   shaping, the async task queue, and the bundled `/demo` UI's backend. Knows
   about HTTP, forms, and status codes. Does **not** know how parsing
   actually works.
2. **`pipeline/`** — the actual document-parsing logic: decode → layout
   analysis → reading order → recognition → post-process/dedupe → assemble.
   Knows nothing about HTTP; raises a plain `PipelineError`
   (`oxr/pipeline/errors.py`) on failure, which `server/routes.py` is
   responsible for translating into a public-facing error message.
3. **`model/`** — thin, stateless-ish HTTP clients to the two external model
   services. Knows nothing about documents, pages, or blocks — just "give me
   an image (or batch of images), here's the raw response".

```text
server/routes.py
   └─► pipeline/orchestrator.py  (process_document)
          ├─► pipeline/layout.py          ──► model/layout_client.py
          ├─► pipeline/reading_order.py   ──► model/client.py
          ├─► pipeline/recognition.py     ──► model/client.py
          ├─► pipeline/postprocess/*      (pure, in-process logic)
          └─► pipeline/assembler.py       (pure, in-process logic)
```

For the full byte-by-byte story of how a document becomes page images, how
those images (and per-block crops) are packaged into HTTP requests to each
model, and how each model's raw text answer is parsed back into structured
`Block`s, see
[Document → Images → Model → Parsed Result](./document-to-model-flow.md).

## Why this separation matters for reading the code

If you're trying to answer "where does X happen?":

- **"How is the HTTP request parsed/validated?"** → `oxr/server/routes.py`
  (look for `_parse_*` helper functions).
- **"What does a parsed document actually contain, structurally?"** →
  `oxr/pipeline/models.py` (the `Block`/`BlockType` data model — read this
  first, everything else operates on lists of `Block`).
- **"What happens between upload and response, in order?"** →
  `oxr/pipeline/orchestrator.py`'s `process_document` /
  `_process_decoded_document` — see
  [Anatomy of a Parse Request](./request-lifecycle.md).
- **"How exactly does one block's crop get turned into text/HTML/LaTeX?"** →
  `oxr/pipeline/recognition.py` + `oxr/pipeline/postprocess/*_postprocess.py`
  — see [The Recognition Pipeline](./pipeline-stages.md).
- **"How is a request actually sent to the model, and what happens on
  timeout/failure?"** → `oxr/model/client.py`, `oxr/model/layout_client.py`.

## One more cross-cutting concern: concurrency limits

The system deliberately bounds how many concurrent HTTP calls it makes to
each downstream model service, independent of how many pages/blocks a
document has, using `asyncio.Semaphore`s sized from config
(`layout_analyze_model.max_concurrency`, `oxr_model.max_concurrency`). A
500-page PDF does not mean 500 concurrent model calls — it means up to
`max_concurrency` calls in flight at any moment, with the rest queued. See
`gather_cancel_on_error` in `oxr/pipeline/concurrency.py`, which is used
everywhere multiple async tasks are fanned out and then joined, and which
cancels the remaining in-flight tasks as soon as any one of them raises,
instead of waiting for stragglers before reporting the error.
