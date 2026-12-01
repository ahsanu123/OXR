# Glossary

Terms you'll see throughout the code and this book, in one place.

**Block** — a single detected/recognized region on a page (a paragraph, a
table, a formula, ...). The core data structure; see `oxr/pipeline/models.py`
and [The Recognition Pipeline](../architecture/pipeline-stages.md).

**BlockType** — the category of a `Block` (`Text`, `Title`, `Table`,
`Formula`, `Picture`, `Page-header`, `Page-footer`, `Stamp`,
`Chemical Structure`, `Code Block`, `Caption`, `Footnote`).

**Layout Analysis (LA)** — the first stage of the pipeline: detecting block
boundaries and types on a page image, performed by a separate service
(`services/layout_analyze/`), not by the `oxr` package itself.

**Reading order (RO)** — the (usually non-trivial, especially for multi-
column layouts) order in which a human would read the detected blocks on a
page. Resolved either by the OXR model directly, or algorithmically via
XY-Cut++ as a fallback/repair mechanism.

**Recognition** — turning one block's cropped image into its final content
string (plain text, LaTeX, HTML, SMILES, ...). Performed by the OXR model via
`oxr/model/client.py`.

**OXR model** — the 1.3B-parameter vision-language model that performs both
recognition and (optionally) reading order, served behind an
OpenAI-compatible HTTP API via vLLM.

**D-FINE** — the object-detection architecture the bundled Layout Analysis
model is based on (`services/layout_analyze/dfine_la/`).

**XY-Cut++** — a deterministic, geometry-based (non-ML) document
reading-order algorithm, vendored in
`oxr/pipeline/_vendor/xycut_plus_plus.py` and used as a fallback/repair tool
in `oxr/pipeline/xycut_order.py` when the OXR model's reading-order output is
missing or invalid.

**Dedupe / de-duplication** — the family of post-processing passes that
remove blocks made redundant by layout/recognition artifacts (e.g. a
decorative box and the table inside it both getting detected as separate
blocks). See the table in
[The Recognition Pipeline](../architecture/pipeline-stages.md#post-processing--de-duplication).

**Full-overlap dedupe** — the stricter, opt-in (`pipeline.full_overlap_dedupe`)
all-categories variant of de-duplication, as opposed to the default,
narrower set of passes.

**Table image placeholder (TIT token)** — the `<tit>N</tit>` marker used to
mask a picture embedded inside a table before sending the table to the
recognition model, later substituted back for the real image; see
`oxr/pipeline/postprocess/table_images.py`.

**Visual parent** — a block whose bounding box fully, visually accounts for
one or more other ("child") blocks' content, making the children redundant
after recognition; see `dedupe_visual_parents` in
`oxr/pipeline/postprocess/overlap_dedupe.py`.

**`PipelineError`** — the one exception type the pipeline layer raises for
expected failure modes; see `oxr/pipeline/errors.py`.

**Settings / `settings`** — the process-wide, singleton configuration object
(`oxr/config/settings.py`), built from YAML + CLI flags + defaults; see
[Configuration Reference](../running/configuration.md).

**Task store** — the in-process-memory store backing `/parse/async` job
status (`oxr/server/queue/memory_store.py`); not a database, and not shared
across multiple server processes.

**Demo** — the bundled `/demo` web UI (`oxr/server/demo/`) and its own
backend endpoints (`demo_api.py`, `demo_store.py`), separate from the main
`/v1/parse/*` programmatic API.

**SoMark** — the company/ecosystem OXR originates from; OXR's `/v1/parse/*`
API is intentionally compatible with SoMark's hosted document-parsing API
and SDKs/CLIs (`somark-py`, `somark-js`), so the same client tools work
against either.
