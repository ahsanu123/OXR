# Anatomy of a Parse Request

This page walks `POST /v1/parse/sync` end-to-end, line by line through the
call chain, for one uploaded PDF. (`/parse/async` and `/parse/async_check`
follow the same pipeline; they just wrap it in a background task and a
polling task-status store, `MemoryTaskStore` — see
[Module-by-Module Reference](./module-reference.md).)

> This page focuses on *control flow* (which function calls which, and when).
> For the exact wire formats involved — how images are encoded, what the
> model HTTP requests/responses look like, and how raw model text is parsed
> back into a `Block` — see
> [Document → Images → Model → Parsed Result](./document-to-model-flow.md).

## 1. HTTP layer: `oxr/server/routes.py`

`parse_sync(...)` receives the multipart form fields (`file`, `api_key`,
`output_formats`, `feature_config`, `extra`, `element_formats`). Before
touching the pipeline at all, it:

1. Parses and validates every optional field with dedicated `_parse_*`
   helpers (`_parse_output_formats`, `_parse_feature_config`, `_parse_extra`,
   `_parse_element_formats`), collecting human-readable error strings rather
   than raising on the first problem.
2. If *any* validation errors were collected, returns **HTTP 200** with
   `code=1133` and the error messages joined into `message` — this API
   intentionally never returns non-2xx status codes for client-input
   problems; see `_api_error(...)`. (This mirrors the SoMark API the project
   is compatible with — see the README's "Send a Parsing Request" section.)
3. Otherwise, calls `process_document(...)` (the pipeline entry point) with
   the parsed, validated options.

```python
result = await process_document(
    file_bytes, file.filename, options.output_formats,
    keep_header_footer=options.keep_header_footer,
    model_options=options.model_options,
    element_formats=options.element_formats,
)
```

Any exception raised by the pipeline is caught here and converted into
`_api_error(get_public_error_message(e), code=1137)` —
`get_public_error_message` (`oxr/pipeline/errors.py`) deliberately strips
internal exception details unless the pipeline explicitly marked a message
as `public_message` on a `PipelineError`, so stack traces/internal URLs never
leak to API clients.

## 2. Decoding: `process_document` in `oxr/pipeline/orchestrator.py`

```python
images = await asyncio.to_thread(_decode_document_images, file_bytes, file_name)
```

`_decode_document_images` dispatches on file extension: `.pdf` goes through
`oxr/utils/pdf.py`'s `pdf_to_images` (rasterizes every page to an image);
anything else is decoded as a single image via OpenCV. This runs in a worker
thread (`asyncio.to_thread`) because it's CPU-bound, not I/O-bound — running
it directly on the event loop would stall every other concurrent request.
The result is validated (non-empty images, valid dimensions) and a decode
failure raises a `PipelineError` with a safe, public message.

From here, `process_document` delegates to `process_decoded_document` →
`_process_decoded_document`, which does the rest. (`process_decoded_document`
also exists as a public seam so the `/demo` UI's code path, which already has
decoded images and wants extra demo-only data back, can skip re-decoding —
see its `demo=True` branch.)

## 3. Phase 1 — Layout Analysis

```python
pages_blocks = await analyze_layouts(images, model_options)
```

`oxr/pipeline/layout.py`'s `analyze_layouts`:

1. Encodes every page image once (`client.encode_images`).
2. Splits pages into batches of `layout_analyze_model.batch_size`.
3. Fires all batches concurrently (via `gather_cancel_on_error`), each one
   bounded by an `asyncio.Semaphore(max_concurrency)` so at most
   `max_concurrency` HTTP requests to the Layout Analysis service are ever in
   flight.
4. Each batch is retried up to `retry_times` on failure (whole-batch retry,
   with a 1-second backoff between attempts).
5. The raw response is parsed into `Block`s by
   `oxr/pipeline/postprocess/layout_postprocess.py`, applying
   `score_threshold` and `nms_iou_threshold` from config.

A `deepcopy` of these raw blocks is kept aside
(`raw_pages_blocks`) — later de-duplication passes need to compare the
*original*, undeduplicated geometry against the cleaned-up result (see
[The Recognition Pipeline](./pipeline-stages.md)).

Page headers/footers are then filtered out of the main block list unless
`keep_header_footer` was requested (and are always filtered for the regular,
non-demo API — only the demo endpoint can ask for them back, as margin
overlays).

## 4. Phase 2 — Reading order + recognition (run together)

Reading order and content recognition **share the same OXR model-service
concurrency budget**
(`model_client.get_request_semaphore()`), so the orchestrator deliberately
runs them as sibling tasks rather than one after the other:

```python
if settings.layout_analyze_model.provides_reading_order:
    return await recognize_pages(*recognition_args)
reading_order_task = asyncio.create_task(resolve_reading_orders(pages_blocks, images, semaphore))
recognition_task = asyncio.create_task(recognize_pages(*recognition_args))
reading_orders, recognized_pages = await gather_cancel_on_error(reading_order_task, recognition_task)
return [[blocks[local_id] for local_id in order] for blocks, order in zip(recognized_pages, reading_orders)]
```

- If your Layout Analysis model already reports reading order
  (`provides_reading_order: true`), OXR skips its own reading-order model
  call entirely and just recognizes blocks in the order the layout model gave
  them.
- Otherwise, `oxr/pipeline/reading_order.py`'s `resolve_reading_orders` asks
  the OXR model for a permutation of block IDs per page (see its module docs
  for how malformed/partial model output is repaired using the XY-Cut++
  algorithm as a fallback — `oxr/pipeline/xycut_order.py`), while
  `oxr/pipeline/recognition.py`'s `recognize_pages` recognizes each block's
  content *independently of order*, concurrently, across the whole document.
- The two results are only zipped together — reordering `recognized_pages`
  by `reading_orders` — once both finish.

See [The Recognition Pipeline](./pipeline-stages.md) for what "recognize each
block" actually involves (cropping, model call, retries, length-limit
recovery, per-type post-processing).

## 5. Cleanup passes

After recognition, several de-duplication/cleanup passes run over each
page's final block list — cross-category duplicate removal, "visual parent"
geometry cleanup (e.g. a Picture block that's actually just the rendering of
a Table that already has its own block), formula-numbering expansion, and
exact-text duplicate removal. Which passes run depends on
`pipeline.full_overlap_dedupe`. This is covered in depth in
[The Recognition Pipeline](./pipeline-stages.md#post-processing--de-duplication).

## 6. Phase 3 — Assembly & output formatting

```python
if "json" in output_formats:
    ...  # serialize_final_blocks per page → {"pages": [...]}
if "markdown" in output_formats:
    outputs["markdown"] = assemble_markdown(pages_blocks)
```

`oxr/pipeline/assembler.py`'s `assemble_markdown` turns each page's blocks
into Markdown text (via
`oxr/pipeline/postprocess/assembly_postprocess.py`) and joins pages with
blank lines. JSON output instead serializes every block's type, bbox,
content, and format via
`oxr/pipeline/postprocess/json_postprocess.py`'s `serialize_final_blocks`.
Both are populated independently — a request can ask for either, both, or
(after validation) neither extra format beyond the defaults.

## 7. Response

`process_document` returns a dict with `file_name`, `outputs` (the requested
formats), and `metadata` (`page_num`, `file_type`, `processing_time_ms`, plus
`debug_timing`/`debug_stats` when `settings.debug` is enabled). `routes.py`
wraps this into the typed `SyncParseResponse` (`oxr/server/schemas.py`) and
FastAPI serializes it to JSON.
