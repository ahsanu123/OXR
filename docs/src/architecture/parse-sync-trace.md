# Function-Level Trace: `curl POST /v1/parse/sync`

This chapter is a static code trace — no server was started and no request was
actually sent. It follows, function by function, what happens when a client
runs the curl command shown in the README and in
[Run It Locally, Step by Step](../running/running-locally.md):

```Bash
curl --fail-with-body http://localhost:8000/v1/parse/sync \
  -F 'file=@document.pdf' \
  -F 'api_key=dummy' \
  -F 'output_formats=markdown' \
  -F 'output_formats=json'
```

All source links point to the pinned commit
[`9fb271d`](https://github.com/ahsanu123/OXR/commit/9fb271de6e2e7ec409b0e0655df56858fe949ad1)
so line numbers stay stable even if the files change later. If you are
reading this on a newer checkout, use the linked lines as a starting point and
re-grep for the function name if it has moved.

> See also: [Anatomy of a Parse Request](./request-lifecycle.md) for the
> conceptual/phase-level view of the same flow. This chapter goes one level
> deeper, into the actual function call chain.

## 1. Entry point: the FastAPI route

[`parse_sync`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/server/routes.py#L294-L321)
is the `@router.post("/parse/sync")` handler that FastAPI invokes for the curl
request above.

**What it does:**
1. Validates and normalizes the multipart form fields by calling
   [`_parse_request_options`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/server/routes.py#L230-L253).
   If any field is invalid it returns a `200` response with an error `code`
   (via `_api_error`) instead of raising an HTTP error — the API always
   answers `200` and encodes failure in the JSON body.
2. Reads the uploaded file into memory with `await file.read()`.
3. Calls
   [`process_document`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/orchestrator.py#L85-L97)
   — this is the single call that runs the *entire* parsing pipeline
   synchronously and is the subject of the rest of this chapter.
4. Wraps the result into a `SyncParseResponse` (defined in
   [`oxr/server/schemas.py`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/server/schemas.py#L7-L15))
   on success, or converts any exception into a public-safe error message via
   [`get_public_error_message`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/errors.py#L10-L14)
   on failure.

### 1.1 Request option parsing (`_parse_request_options`)

[`_parse_request_options`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/server/routes.py#L230-L253)
fans out to four small validators, each returning `(parsed_value, errors)`:

| Function | Source | Validates |
|---|---|---|
| `_parse_output_formats` | [routes.py#L69-L84](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/server/routes.py#L69-L84) | `output_formats` is a subset of `{markdown, json}` |
| `_parse_element_formats` | [routes.py#L179-L227](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/server/routes.py#L179-L227) | `element_formats` JSON (image/formula/table/cs rendering) |
| `_parse_feature_config` | [routes.py#L115-L144](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/server/routes.py#L115-L144) | `feature_config` JSON, currently only `keep_header_footer` |
| `_parse_extra` | [routes.py#L147-L176](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/server/routes.py#L147-L176) | `extra` JSON model options (`temperature`, `top_p`, `repetition_penalty`) |

For the curl example above (no `feature_config`, `extra`, or
`element_formats`), all four return their defaults with no errors, so
`ParseRequestOptions` ends up as `output_formats=["markdown", "json"]`,
`keep_header_footer=False`, empty `model_options`, and default
`element_formats` (`{"image": "url", "formula": "latex", "table": "html",
"cs": "smiles"}`).

## 2. Orchestration entry: `process_document`

[`process_document`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/orchestrator.py#L85-L97)
does two things, then delegates everything else:

1. Decodes the uploaded bytes into page images on a worker thread via
   `asyncio.to_thread(_decode_document_images, ...)`.
2. Calls
   [`process_decoded_document`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/orchestrator.py#L100-L121),
   which (for the sync endpoint, `demo=False`) sets up an `ImageAssets`
   context and calls the private worker
   [`_process_decoded_document`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/orchestrator.py#L126-L136)
   that contains the real pipeline.

### 2.1 Document decoding — `_decode_document_images` → `pdf_to_images`

[`_decode_document_images`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/orchestrator.py#L60-L81)
branches on the file extension:

- `.pdf` → [`pdf_to_images`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/utils/pdf.py#L11-L21)
  renders each page to a PNG at 150 DPI using `sopdf` (behind a process-wide
  `threading.Lock`, because the underlying PDFium library is not safe for
  concurrent use across documents) and decodes each page with
  `cv2.imdecode` into a BGR `np.ndarray`.
- any other extension → the raw bytes are decoded directly as a single image
  with `cv2.imdecode`.

The result (one `np.ndarray` per page) is validated: every page must be a
non-empty 2D/3D array, otherwise a `PipelineError("Unable to decode document
into valid page images.")` is raised and surfaces to the client as the
`parse_sync` error branch.

## 3. The recognition pipeline (`_process_decoded_document`)

[`_process_decoded_document`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/orchestrator.py#L126-L135)
runs four phases in sequence. Phase timings are recorded with
`time.perf_counter()` and (when `settings.debug` is on) returned in
`metadata.debug_timing`.

### 3.1 Phase 1 — Layout analysis: `analyze_layouts`

[`analyze_layouts`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/layout.py#L49-L87)
detects regions (text, title, table, formula, picture, …) on every page.

1. PNG-encodes every page image via `LayoutAnalyzeClient.encode_images`.
2. Splits pages into batches of `batch_size` (service config) to bound
   request size.
3. Dispatches one
   [`process_layout_batch`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/layout.py#L14-L46)
   coroutine per batch, all gathered concurrently through
   [`gather_cancel_on_error`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/concurrency.py#L6-L15)
   (cancels every sibling task the moment one batch fails, instead of leaving
   orphaned in-flight HTTP calls).

Each `process_layout_batch` call, guarded by an `asyncio.Semaphore` that caps
concurrent upstream requests:

- Issues an HTTP POST to the layout-analysis ("D-FINE") model service through
  [`LayoutAnalyzeClient.request_batch`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/model/layout_client.py#L43-L52)
  — the **only real outbound HTTP POST in the whole trace that isn't the
  original client request**, hitting `<layout_service_url>/inference` with the
  page PNGs as multipart `files`.
- Converts the raw JSON response into `Block` objects via
  [`parse_layout_batch`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/postprocess/layout_postprocess.py#L90-L95),
  which validates the schema, filters by `score_threshold`, and applies
  class-wise non-max suppression (`_classwise_nms`) to drop overlapping
  duplicate detections.
- Retries the whole batch up to `retry_times` on failure, raising a
  `PipelineError` (HTTP 503 by default) after the final attempt.

Unless `keep_header_footer=True` was requested, page-header/footer blocks are
then stripped from `pages_blocks` before recognition.

### 3.2 Phase 2 — Reading order + recognition (concurrent)

The orchestrator acquires a single shared
[`model_client.get_request_semaphore()`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/model/client.py#L68-L80)
that bounds concurrent calls into the OXR vision model service, then runs one
of two strategies inside `recognize_body()`:

- If the layout model already provides reading order
  (`settings.layout_analyze_model.provides_reading_order`), only
  [`recognize_pages`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/recognition.py#L221-L251)
  runs.
- Otherwise,
  [`resolve_reading_orders`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/reading_order.py#L286)
  and `recognize_pages` run **concurrently** (via `gather_cancel_on_error`),
  since both only need the layout blocks/images, and the reading order is
  applied to reorder the already-recognized blocks afterward.

#### 3.2.1 `resolve_reading_orders` → `_resolve_page_reading_order`

For each page,
[`_resolve_page_reading_order`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/reading_order.py#L192-L271):

1. Skips the model entirely if the page has 0 or 1 blocks (trivial order).
2. Builds a prompt describing each block's type/bbox
   (`build_reading_order_prompt`) and calls
   `OXRModelClient.request_reading_order`, which goes through
   [`_call_vision_model`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/model/client.py#L110-L150)
   — another real outbound HTTP POST, this time an OpenAI-compatible
   `chat.completions.create` call to `settings.oxr_model.url`.
3. Parses the model's numeric ordering with
   [`parse_reading_order`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/reading_order.py#L47).
   If parsing fails it falls back, in order, to
   `repair_incomplete_reading_order` →
   [`supplement_incomplete_reading_order`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/reading_order.py#L160-L188)
   (fills gaps with a geometric `xycut_plus_order` pass) → a full geometric
   `xycut_plus_order` fallback if the model output is unusable after all
   retries.

#### 3.2.2 `recognize_pages` → `recognize_block` → `_request_block`

[`recognize_pages`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/recognition.py#L221-L251)
builds one recognition task per block across all pages (optionally grouping
"table-contained pictures" via
[`group_table_images`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/postprocess/table_images.py#L37-L94)
so a picture nested inside a table is recognized together with its parent
table rather than separately), then runs them all concurrently with
`gather_cancel_on_error`.

[`recognize_block`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/recognition.py#L91-L219)
per block:

1. Crops the block's bounding box out of the page image (`crop_image`).
2. `PICTURE` blocks (and chemical structures requested as `image`) skip the
   model entirely and go straight to
   [`postprocess_picture`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/postprocess/picture_postprocess.py#L8-L19),
   which saves the crop as an image asset and returns a markdown image
   reference.
3. If the block is a table containing nested pictures,
   [`prepare_table_images`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/postprocess/table_images.py#L106-L157)
   overlays numbered color-coded placeholder tokens on those picture regions
   before OCR, so the model can reference them by ID instead of hallucinating
   image content.
4. Otherwise it calls
   [`_request_with_retries`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/recognition.py#L48-L67)
   wrapping
   [`_request_block`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/recognition.py#L70-L87),
   which dispatches by block type to one of the `OXRModelClient` methods —
   `recognize_table` / `recognize_formula` / `recognize_code` /
   `recognize_chemical_structure` / `recognize_text` — **all of which end up
   calling the same**
   [`_call_vision_model`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/model/client.py#L110-L150)
   **HTTP POST** described below, just with a different prompt template from
   [`oxr/model/prompts.py`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/model/prompts.py).
5. If the model's `finish_reason == "length"` (output was truncated), the
   block is retried once with a recovery strategy: tables are re-sent at a
   smaller image scale (`TABLE_LENGTH_RECOVERY_SCALE = 0.75`); textual block
   types are re-sent with a higher `repetition_penalty`
   (`LENGTH_RECOVERY_REPETITION_PENALTY = 1.1`) to discourage repetition
   loops that eat the token budget.
6. The raw model text is normalized by a type-specific postprocessor:
   - Table → [`restore_table_images`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/postprocess/table_images.py#L226-L263) (swap placeholder IDs back for real images) then [`postprocess_table`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/postprocess/table_postprocess.py#L5-L17) (HTML/markdown cleanup)
   - Formula → [`postprocess_formula`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/postprocess/formula_postprocess.py#L454)
   - Code → [`postprocess_code`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/postprocess/code_postprocess.py#L6-L13)
   - Chemical structure → [`postprocess_chemical_structure`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/postprocess/chemical_structure_postprocess.py#L30)
   - Everything else (text/title/caption/footnote/...) → [`postprocess_text`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/postprocess/text_postprocess.py#L5-L12)

#### The actual HTTP POST to the recognition model: `_call_vision_model`

[`_call_vision_model`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/model/client.py#L110-L150)
is the single choke point for every vision-model call (text, table, formula,
code, chemical structure, reading order, and the diagnostic layout-analysis
prompt):

1. Encodes the crop as a base64 PNG data URL (`_image_to_data_url` →
   `_encode_image`).
2. Resolves effective `temperature` / `top_p` / `repetition_penalty` via
   [`resolve_model_options`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/model/client.py#L40-L48),
   layering any caller-supplied `extra.*` overrides (from the curl request's
   `extra` field) on top of `DEFAULT_MODEL_OPTIONS`.
3. Issues `self.client.chat.completions.create(...)` through the `openai`
   Python SDK's `AsyncOpenAI` client, targeting `settings.oxr_model.url` —
   this is the real outbound HTTP POST (an OpenAI-compatible
   `/chat/completions` request) wrapped in `asyncio.wait_for` for a hard
   timeout.
4. Wraps the response content in a
   [`ModelOutput`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/model/client.py#L21-L37)
   (a `str` subclass) carrying `finish_reason` and token `usage` alongside the
   text, so callers can branch on truncation without a second return value.

### 3.3 Post-recognition cleanup (dedupe passes)

Back in
[`_process_decoded_document`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/orchestrator.py#L195-L231),
once every block has been recognized, several cleanup passes run per page to
remove duplicate/overlapping detections that slipped past layout NMS:

| Function | Purpose |
|---|---|
| [`dedupe_systematic_cross_category_blocks`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/postprocess/cross_category_dedupe.py#L33) | Drops dense Text/Formula pairs that are exact duplicates of each other |
| `expand_formula_numbering_blocks` | Splits off "(1)"-style equation numbers into their own notes |
| [`dedupe_full_overlaps`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/postprocess/full_overlap_dedupe.py#L164) (when `settings.pipeline.full_overlap_dedupe` is on) | Conservative containment/near-identical-intersection cleanup, informed by [`dedupe_visual_parents`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/postprocess/overlap_dedupe.py#L36) for "does a big image already visually contain these smaller kept blocks" checks |
| [`dedupe_visual_parents`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/postprocess/overlap_dedupe.py#L36) / [`dedupe_complete_text`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/postprocess/overlap_dedupe.py#L104) (the legacy, non-full-overlap path) | Remove a parent box only when its children provably reproduce its content/ink |
| [`dedupe_exact_textual_blocks`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/postprocess/exact_text_dedupe.py#L12) | Keeps the highest-confidence block among exact cross-category textual duplicates |

Which path runs is controlled entirely by the `_SYSTEMATIC_CROSS_CATEGORY_DEDUPE`,
`_VISUAL_PARENT_DEDUPE`, `_COMPLETE_TEXT_DEDUPE` module constants and the
`full_overlap_dedupe` setting — none of these are exposed through the API.

## 4. Phase 3 — Assembly & output formatting

Back in `_process_decoded_document`, once `pages_blocks` is final, the output
is built per the requested `output_formats` (`["markdown", "json"]` for the
curl example, so **both** branches run):

- **`json`** — for each page,
  [`serialize_final_blocks`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/postprocess/json_postprocess.py#L21-L29)
  turns `Block` objects into plain dicts, folding any surviving formula-number
  witnesses back into their formula block and keeping true orphans as
  `unattached_formula_numbering` notes. Pages are collected into
  `outputs["json"] = {"pages": [...]}`.
- **`markdown`** —
  [`assemble_markdown`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/assembler.py#L6-L15)
  calls
  [`blocks_to_markdown`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/pipeline/postprocess/assembly_postprocess.py#L41-L44)
  per page (joins each block's content with type-aware separators — e.g. a
  "tight" separator between a caption and the figure it labels), concatenates
  pages with blank lines, then runs
  `space_markdown_math` to fix spacing around LaTeX row breaks inside
  `$...$`/`$$...$$` math.

`metadata` is assembled with `page_num`, `file_type`, and
`processing_time_ms`; if `settings.debug` is true it also includes
per-phase `debug_timing` and `debug_stats` (block counts by type).

Because this is the `demo=False` sync path, the `if demo:` block (which would
additionally build `demo_pages` with embedded source-line ranges for the
visual debugger) is skipped entirely.

## 5. Returning to the client

Execution returns up through `_process_decoded_document` →
`process_decoded_document` → `process_document` → `parse_sync`, which wraps
`result` into:

```python
SyncParseResponse(
    message="任务成功",
    warnings=options.warnings,
    data=SyncParseData(
        task_id=task_id,          # generated with uuid.uuid4(), not persisted anywhere for sync
        error=None,
        result=_build_result_payload(result),  # {"file_name": ..., "outputs": {...}}
        metadata=result["metadata"],
    ),
)
```

FastAPI serializes this `SyncParseResponse` Pydantic model
([`oxr/server/schemas.py`](https://github.com/ahsanu123/OXR/blob/9fb271de6e2e7ec409b0e0655df56858fe949ad1/oxr/server/schemas.py#L7-L15))
to JSON and that is what the `curl` command receives as the HTTP response
body. If any exception propagated out of `process_document` instead, `parse_sync`
catches it and responds `200` with
`get_public_error_message(e)` and `code=1137` so clients never see internal
exception details.

## 6. Call-chain summary (top to bottom)

```
curl -F file=@document.pdf ... POST /v1/parse/sync
└─ parse_sync                               oxr/server/routes.py:295
   ├─ _parse_request_options                oxr/server/routes.py:230
   └─ process_document                      oxr/pipeline/orchestrator.py:85
      ├─ _decode_document_images             oxr/pipeline/orchestrator.py:60
      │  └─ pdf_to_images                    oxr/utils/pdf.py:11
      └─ process_decoded_document            oxr/pipeline/orchestrator.py:100
         └─ _process_decoded_document        oxr/pipeline/orchestrator.py:126
            ├─ analyze_layouts               oxr/pipeline/layout.py:49
            │  └─ process_layout_batch       oxr/pipeline/layout.py:14
            │     ├─ LayoutAnalyzeClient.request_batch   oxr/model/layout_client.py:43   [HTTP POST → layout service]
            │     └─ parse_layout_batch      oxr/pipeline/postprocess/layout_postprocess.py:90
            ├─ resolve_reading_orders        oxr/pipeline/reading_order.py:286   (only if layout model lacks native RO)
            │  └─ _resolve_page_reading_order  oxr/pipeline/reading_order.py:192
            │     └─ model_client.request_reading_order → _call_vision_model   oxr/model/client.py:110   [HTTP POST → OXR model]
            ├─ recognize_pages               oxr/pipeline/recognition.py:221
            │  └─ recognize_block            oxr/pipeline/recognition.py:91
            │     ├─ postprocess_picture     oxr/pipeline/postprocess/picture_postprocess.py:8     (PICTURE blocks: no model call)
            │     ├─ _request_block → model_client.recognize_*  oxr/pipeline/recognition.py:70
            │     │  └─ _call_vision_model   oxr/model/client.py:110   [HTTP POST → OXR model]
            │     └─ postprocess_table / postprocess_formula / postprocess_code /
            │        postprocess_chemical_structure / postprocess_text
            ├─ dedupe_systematic_cross_category_blocks / dedupe_full_overlaps /
            │  dedupe_visual_parents / dedupe_complete_text / dedupe_exact_textual_blocks
            ├─ serialize_final_blocks        oxr/pipeline/postprocess/json_postprocess.py:21      (output_formats=json)
            └─ assemble_markdown             oxr/pipeline/assembler.py:6                          (output_formats=markdown)
               └─ blocks_to_markdown         oxr/pipeline/postprocess/assembly_postprocess.py:41
```

Three kinds of outbound HTTP POST happen during this trace, all initiated by
the OXR server itself (not by the original curl client): one batch call per
page-batch to the layout-analysis service, one reading-order call per page
(skipped if the layout model already returns order), and one recognition call
per detected block (text/table/formula/code/chemical-structure), each
possibly repeated on retry or length-recovery.
