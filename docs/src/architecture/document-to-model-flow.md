# Document → Images → Model → Parsed Result

This chapter is the low-level, wire-format companion to
[Anatomy of a Parse Request](./request-lifecycle.md). That page tells you
*which function calls which, in what order*; this page tells you exactly
*what bytes go over the wire* at each hop: how a PDF becomes pixel arrays,
how those pixels get packaged into HTTP requests to each model, what each
model is asked to do and in what format it answers, and how that raw text
answer is turned back into a structured `Block`.

If you only remember one sentence from this chapter: **the two ML models are
pure "image/text in, text out" HTTP services; every byte of structure in the
final JSON/Markdown output is reconstructed by plain Python parsing code in
`oxr/pipeline/`, not by the models returning structured data directly.**

## Step 1 — Turning the uploaded file into page images

Entry point: `_decode_document_images` in `oxr/pipeline/orchestrator.py`,
dispatching purely on file extension.

**PDF** (`oxr/utils/pdf.py`, `pdf_to_images`):

```python
def pdf_to_images(pdf_bytes: bytes, dpi: int = 150) -> list[np.ndarray]:
    with _PDFIUM_LOCK:
        images = []
        with sopdf.open(stream=pdf_bytes) as doc:
            for page in doc.pages:
                png_bytes = page.render(dpi=dpi)
                nparr = np.frombuffer(png_bytes, np.uint8)
                cv_image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                images.append(cv_image)
        return images
```

- `sopdf` (the project's own PDF library, built on PDFium) rasterizes every
  page to a PNG at a fixed **150 DPI** — this is the single resolution every
  downstream model sees a page at; there's no per-page or per-request DPI
  override in this codebase today.
- `cv2.imdecode(..., cv2.IMREAD_COLOR)` turns that PNG into a
  height×width×3 BGR `numpy.ndarray` — OpenCV's native in-memory image
  representation, and the representation `Block.bbox` coordinates and every
  crop in this codebase are expressed in.
- `_PDFIUM_LOCK` is a plain `threading.Lock`, not an `asyncio.Lock`: PDFium is
  not safe to call from multiple threads at once *process-wide*, even for
  unrelated documents, so every `pdf_to_images` call (across every concurrent
  request) serializes on this one lock. (This is why decoding happens inside
  `asyncio.to_thread(...)` in the orchestrator — it's both CPU-bound *and*
  needs to run off the event loop so the lock-wait doesn't block other async
  work.)

**Any other extension** (image upload): a single `cv2.imdecode` call turns
the raw bytes directly into one BGR image — no PDF library involved, and the
rest of the pipeline treats a 1-page "document" identically to a multi-page
PDF (`images` is always `list[np.ndarray]`, length 1 for a plain image
upload).

Either way, `_decode_document_images` validates the result before returning:
every image must be a non-empty 2-D or 3-D array with nonzero width and
height, or the whole request fails fast with a safe, public
`PipelineError("Unable to decode document into valid page images.")` —
corrupt files never reach either model service.

## Step 2 — Sending whole pages to the Layout Analysis model

Module: `oxr/pipeline/layout.py` + `oxr/model/layout_client.py`.

1. **Encode once.** `LayoutAnalyzeClient.encode_images` re-encodes every
   decoded page image back to PNG bytes (`cv2.imencode(".png", image)`).
   Pages are encoded once up front, then sliced into batches — the network
   payload is prepared before concurrency/batching decisions are made.
2. **Batch.** `analyze_layouts` slices the encoded pages into chunks of
   `layout_analyze_model.batch_size` (default 8) and fires all batches
   concurrently (bounded by `max_concurrency`).
3. **Wire format: multipart/form-data.** `request_batch` posts every image in
   a batch as a separate `images` form field —
   `("images", ("page-0.png", <bytes>, "application/octet-stream"))` for
   each page — to the configured service's `/inference` endpoint (the client
   tolerates a URL that already ends in `/v1/layout/analyze` by stripping
   that suffix, for compatibility with an older endpoint naming scheme).
4. **Response shape.** The service is expected to answer with:
   ```json
   {
     "status": "success",
     "params": {},
     "data": {
       "labels": [[3, 8, ...], ...],   // one list of class IDs per page
       "boxes":  [[[x1,y1,x2,y2], ...], ...],
       "scores": [[0.97, 0.52, ...], ...]
     }
   }
   ```
   with one outer list entry per page in the batch, and parallel
   `labels[i]`/`boxes[i]`/`scores[i]` lists per page.
5. **Parsing: `parse_layout_batch`** (`oxr/pipeline/postprocess/layout_postprocess.py`)
   turns that raw JSON into `list[list[Block]]`:
   - Every field is defensively validated (right types, finite numbers,
     scores in `[0, 1]`, nondegenerate boxes, matching list lengths) —
     a malformed response raises a descriptive `ValueError` rather than
     silently producing garbage blocks.
   - Each integer `label` is mapped through the fixed
     `LA_CLASS_ID_TO_BLOCK_TYPE` tuple (position 0 = `Caption`, 1 =
     `Footnote`, 2 = `Formula`, ... 11 = `Chemical Structure` — this ordering
     is a contract with the Layout Analysis model and must match exactly if
     you swap in a different layout model).
   - Boxes are clamped to the page's actual pixel dimensions.
   - Candidates below `score_threshold` are dropped.
   - `_classwise_nms` then runs greedy, per-class non-maximum suppression
     (highest score first) using `nms_iou_threshold`, removing boxes of the
     *same* `BlockType` that overlap another, higher-scoring box of that same
     type by more than the IoU threshold — this is why
     `nms_iou_threshold: null` in config means "skip NMS entirely".
   - Every surviving candidate becomes a `Block` with `content=""` and
     `format=ContentFormat.TEXT` — layout analysis only ever determines
     `type`/`bbox`/`layout_score`; `content` is filled in later, in Step 4.

## Step 3 — Reading order: asking the OXR model to rank the boxes

Module: `oxr/pipeline/reading_order.py` + `oxr/model/prompts.py`.

Unlike recognition, which sends an *image crop*, reading order sends the
**whole page image** plus a **text description of every detected box**, and
asks the model to answer with an ordering — it never sees per-block crops in
isolation here, because reading order is inherently about the relationships
between blocks.

`build_reading_order_prompt` renders each block as one line:

```text
0 | <|object_ref_start|>Title<|object_ref_end|> | <|box_start|>(120,45),(880,90)<|box_end|>
1 | <|object_ref_start|>Text<|object_ref_end|> | <|box_start|>(120,110),(880,640)<|box_end|>
```

Box coordinates are rescaled into a fixed **0–1000** integer grid
(`_format_bbox`: `scale = 1000 / width` or `1000 / height`), independent of
the page's actual pixel size — this normalization is a convention the OXR
model was trained to expect (`<|box_start|>`/`<|object_ref_start|>` are
literal, model-specific special tokens, not Markdown). These rendered lines
are substituted into the fixed `PROMPT_READING_ORDER` template, which asks
for "a whitespace-separated permutation of 0-based box IDs only" — e.g. the
model is expected to answer with something like `"1 0 3 2"`.

The response is handed to `parse_reading_order`, which accepts **only** a
strict, complete, duplicate-free permutation of `0..block_count-1` — anything
else raises. Because real model output is occasionally slightly short or
duplicated, two repair layers sit in front of that strict check (see
[The Recognition Pipeline](./pipeline-stages.md) and `reading_order.py`'s
module docstring for the exact rules): `repair_incomplete_reading_order`
retries with a nearly-complete answer (1–2 missing IDs for small/large pages
respectively) by slotting the missing IDs in using **XY-Cut++**
(`oxr/pipeline/xycut_order.py`, a deterministic geometric reading-order
algorithm) as a tie-break reference; `supplement_incomplete_reading_order` is
a last-resort version of the same idea used only after every retry attempt
has already failed, and only if at least half of the IDs came from the model.
If a layout model sets `provides_reading_order: true` in config, this entire
step is skipped — the layout model's own box order is trusted as-is.

## Step 4 — Recognition: asking the OXR model what a block contains

Module: `oxr/pipeline/recognition.py` + `oxr/model/client.py`.

This is where each individual `Block`'s `bbox` finally gets used to **crop**
the page image (`crop_image`, `oxr/utils/image.py` — rounds the
floating-point layout coordinates to the nearest pixel and clamps them to the
image bounds), and the crop is sent to the OXR model in its own, separate
request — one HTTP call per block, all fanned out concurrently across the
whole document and bounded by `oxr_model.max_concurrency`.

**Wire format: OpenAI-compatible multimodal chat completion.**
`OXRModelClient._call_vision_model` builds a request shaped exactly like
a normal OpenAI vision-chat request:

```python
content = [
    {"type": "image_url", "image_url": {"url": self._image_to_data_url(image)}},
    {"type": "text", "text": prompt},
]
await self.client.chat.completions.create(
    model=self.config.model_name,
    messages=[{"role": "user", "content": content}],
    temperature=..., top_p=..., max_tokens=...,
    extra_body={"repetition_penalty": ...},
)
```

- `_image_to_data_url` re-encodes the crop as PNG and inlines it as a
  `data:image/png;base64,...` URL — the crop never needs to be hosted
  anywhere; it travels inside the JSON request body itself.
- **The prompt is chosen purely by `block.type`** (`_request_block`), from
  the fixed templates in `oxr/model/prompts.py` — there is no per-document
  or per-request prompt customization beyond the sampling parameters
  (`temperature`/`top_p`/`repetition_penalty`) exposed via the `extra` form
  field:

  | `BlockType` | Prompt | Expected answer format |
  |---|---|---|
  | `Table` | *"Recognize the table of the image into html format."* | an HTML `<table>` (optionally fenced in ```` ``` ````) |
  | `Formula` | *"Recognize the formula of the image into KaTex format."* | LaTeX/KaTeX source |
  | `Code Block` | *"Recognize the code of the image into markdown code format."* | a fenced ```` ```...``` ```` code block |
  | `Chemical Structure` | *"Recognize the chemical structure of the image into SMILES."* | a SMILES string, possibly wrapped (e.g. `\smiles{...}`) |
  | everything else (`Text`, `Title`, `Caption`, `Footnote`, headers/footers, `Stamp`) | *"Recognize the content of the image."* | plain recognized text |
  | `Picture` | *(no model call — see below)* | — |

- **`Picture` blocks skip the model entirely.** `recognize_block` special-
  cases `BlockType.PICTURE` (and `Chemical Structure` blocks explicitly
  requesting `element_formats["cs"] == "image"`) to call
  `postprocess_picture` directly on the crop, with no recognition request at
  all — a picture's "content" is the image itself, saved as an asset and
  referenced by a Markdown image link (`![](...)`), not recognized text.
- The response's `finish_reason` is inspected: if it's `"length"` (the model
  hit `max_tokens`), the request is retried once with a type-specific
  recovery strategy — a smaller table crop, or a higher `repetition_penalty`
  for text-like blocks — described in full in
  [The Recognition Pipeline](./pipeline-stages.md).

## Step 5 — Parsing the model's raw text back into structured content

The model's answer at this point is **just a string** — there is no schema
enforcement from the model side. Every `BlockType` has its own small, pure
parsing function in `oxr/pipeline/postprocess/*_postprocess.py` that turns
that raw string into the block's final `content`/`format`:

- **Table** (`table_postprocess.py`) — `strip_table_code_fence` removes a
  ```` ```html ```` wrapper if present; if the caller requested
  `element_formats["table"] = "markdown"`, `html_table_to_markdown`
  (`oxr/utils/table.py`) parses the HTML with Python's built-in
  `html.parser.HTMLParser` (tracking `rowspan`/`colspan` per cell) and
  re-renders it as a Markdown table; otherwise the (fence-stripped,
  whitespace-trimmed) HTML is kept as-is, `format = ContentFormat.HTML`.
- **Formula** (`formula_postprocess.py`) — runs several LaTeX-specific
  cleanup passes (e.g. `space_latex_row_breaks`, protecting embedded HTML/
  Markdown fences from being mistaken for math delimiters) and splits out any
  numbering text adjacent to the formula into a separately tracked
  `FORMULA_NUMBERING_ROLE` entity — see
  [The Recognition Pipeline](./pipeline-stages.md).
- **Code Block** (`code_postprocess.py`) — extracts the inner text of a
  ```` ``` ```` fenced block with a regex if the model wrapped its answer in
  one, then re-wraps the trimmed result in a single generic fence
  (`format = ContentFormat.MARKDOWN`) regardless of what language fence the
  model used, if any.
- **Chemical Structure** (`chemical_structure_postprocess.py`) — strips code
  fences, LaTeX math delimiters (`$...$`, `$$...$$`, `\[...\]`, `\(...\)`),
  and an optional `\smiles{...}` wrapper down to the bare SMILES string, then
  re-wraps it as `$\smiles{<smiles>}$` — the syntax SoMarkDown's renderer
  expects.
- **Text / Title / Caption / Footnote / headers / Stamp**
  (`text_postprocess.py`) — trims whitespace, collapses repeated blank
  lines, and moves any formula-numbering text that leaked into running text
  outside of inline math delimiters.
- **Picture** — no model output to parse; see Step 4.

At the end of this step, every `Block` in every page has a final
`content`/`format`, and the pipeline moves on to the cleanup/de-duplication
passes and assembly described in
[The Recognition Pipeline](./pipeline-stages.md) and
[Anatomy of a Parse Request](./request-lifecycle.md) — those pages pick up
exactly where this one leaves off.

## The whole flow, end to end

```text
PDF/image bytes
   │  pdf_to_images() [sopdf @ 150 DPI]  or  cv2.imdecode()
   ▼
list[np.ndarray]  (one BGR image per page)
   │  encode_images() → PNG bytes, batched
   │  multipart POST .../inference  (Layout Analysis service)
   ▼
JSON {labels, boxes, scores}
   │  parse_layout_batch()  → validate, threshold, classwise NMS
   ▼
list[list[Block]]   (type + bbox + layout_score; content="" so far)
   │
   ├─► build_reading_order_prompt() + whole page image
   │   POST /chat/completions (OXR model)  →  "1 0 3 2 ..."
   │   parse_reading_order() [+ XY-Cut++ repair/fallback]
   │                                            ▼
   │                                    per-page block order
   │
   └─► for every block: crop_image(bbox) → PNG → base64 data URL
       POST /chat/completions (OXR model, prompt chosen by BlockType)
       raw text answer
          │  postprocess_table / _formula / _code / _chemical_structure / _text
          │  (Picture: postprocess_picture, no model call)
          ▼
       Block.content / Block.format finalized
   │
   ▼
dedupe passes → assemble_markdown() / serialize_final_blocks()
   │
   ▼
{"markdown": "...", "json": {"pages": [...]}}
```

## Want to run this in Rust instead of Python?

Everything on this page — rasterization, the layout-analysis call, the
recognition-model call, and every postprocessor — has a dedicated Rust
porting guide: see
[Porting OXR to Rust](../porting-to-rust/overview.md), which walks through
the real OXR-1.0 model internals (a Qwen3 text decoder fused with a
SigLIP2-NaViT vision tower) and how to reproduce this same flow with
`candle`, `clap`, and `axum`.
