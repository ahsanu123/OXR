# The Recognition Pipeline

This page is the deep dive into `oxr/pipeline/recognition.py` and
`oxr/pipeline/postprocess/`, i.e. "what exactly happens to one `Block` after
layout analysis found it, and how do the final pages get cleaned up?"

## The core data model: `Block`

Every stage of the pipeline operates on `oxr.pipeline.models.Block`:

```python
@dataclass
class Block:
    idx:     int              # position within the page (reading order, once resolved)
    type:    BlockType        # Text, Title, Table, Formula, Picture, ...
    bbox:    list[float]      # [x1, y1, x2, y2] pixel coordinates in the page image
    content: str              # recognized content (plain text / HTML / LaTeX / SMILES / URL)
    format:  ContentFormat    # how to interpret `content` (text / html / latex / markdown)
    text_before: str = ""     # e.g. formula numbering captured adjacent to a formula
    text_after: str = ""
    generated_role: str = ""  # internal tag, e.g. "table_embedded_image"
    layout_score: float | None = None
```

A `Block` starts life from the Layout Analysis response with only `idx`,
`type`, `bbox`, and `layout_score` populated (`content` empty). Recognition
fills in `content`/`format`. Post-processing may replace a `Block` with a
`dataclasses.replace(...)`-derived copy (blocks are treated as
effectively-immutable once created — see any `*_postprocess.py` function,
which returns a *new* `Block` rather than mutating the input in place).

## Per-block recognition: `recognize_block(...)`

For each surviving `Block` (one call per block, fanned out concurrently
across the whole document — not just within a page — and bounded by the OXR
model's shared semaphore):

1. **Crop** — `crop_image(page_image, block.bbox)` extracts just this
   block's pixels.
2. **Dispatch by type** (`_request_block`):
   - `Picture` → no model call at all; the crop is saved as an asset file
     and referenced by URL/base64 (`postprocess_picture`).
   - `Chemical Structure` with `element_formats["cs"] == "image"` → same
     picture-only path (opt-out of SMILES recognition).
   - `Table` → `model_client.recognize_table(...)`.
   - `Formula` → `model_client.recognize_formula(...)`.
   - `Code Block` → `model_client.recognize_code(...)`.
   - everything else (`Text`, `Title`, `Caption`, `Footnote`, headers/footers,
     `Stamp`, `Chemical Structure` as SMILES) →
     `model_client.recognize_text(...)`.
3. **Retry** — `_request_with_retries` retries the whole model call up to
   `oxr_model.retry_times` times (1 second backoff) before raising a
   `PipelineError`.
4. **Length-limit recovery** — if the model's response was truncated
   (`finish_reason == "length"`), the block is retried *once* with a
   type-specific recovery strategy before giving up and keeping the
   truncated output:
   - `Table` → re-crop at a smaller scale (`TABLE_LENGTH_RECOVERY_SCALE =
     0.75`) so the same token budget covers less visual complexity.
   - Text-like blocks → same crop, but a higher `repetition_penalty`
     (`LENGTH_RECOVERY_REPETITION_PENALTY = 1.1`) to discourage the
     repetition loops that often cause runaway length.
   - Other types have no defined recovery and keep the truncated text as-is
     (with a warning logged).
5. **Per-type post-processing** — the raw string the model returned is
   turned into a final `Block.content`/`format` by one of
   `postprocess_table`, `postprocess_formula`, `postprocess_code`,
   `postprocess_chemical_structure`, or `postprocess_text`
   (`oxr/pipeline/postprocess/*_postprocess.py`).

## Table-embedded pictures: a special case

If `pipeline.table_image_placeholders` is enabled, pictures that are fully
contained inside a table are **not** recognized as separate `Picture` blocks
in the usual sense. Instead (`oxr/pipeline/postprocess/table_images.py`):

1. `group_table_images(...)` finds, for each `Table` block, which `Picture`
   blocks (above `table_image_min_score` confidence) sit inside it.
2. Those nested pictures are masked out of the table's crop and replaced with
   numbered `<tit>N</tit>` placeholder tokens before sending the table image
   to the model (`prepare_table_images`), so the table-recognition model
   describes *structure* without having to also transcribe embedded images.
3. After the model returns its table markup, `restore_table_images(...)`
   substitutes each `<tit>N</tit>` token back out for the real, separately
   saved picture asset.
4. If anything about this placeholder round-trip goes wrong (an ID is
   missing, recognition itself fails) the code falls back to
   `table_image_fallback`, which preserves the *original, un-split* table
   image rather than risk a broken/partial result — see the `try`/`except`
   blocks around `prepare_table_images`/`restore_table_images` calls in
   `recognize_block`.

The nested `Picture` blocks themselves are marked `unchanged_block(...)` in
`recognize_pages` and skipped during the main per-block task fan-out, since
their content is produced as a side effect of the parent table's recognition.

## Post-processing & de-duplication

After every block has been recognized (and reading order applied), several
page-level passes clean up the result before assembly. These operate on
`list[Block]`, are pure/synchronous, and run per-page:

| Pass | Module | What it does |
|---|---|---|
| Cross-category dedupe | `cross_category_dedupe.py` | Removes blocks that are clear duplicates across unrelated categories produced by a single layout artifact (only when `full_overlap_dedupe` is **off**). |
| Formula numbering expansion | `formula_postprocess.py` | Promotes `text_before`/`text_after` formula-numbering text that was captured alongside a `Formula` block into its own tracked entity, so it survives later cleanup without being bundled into the formula's content. |
| Visual-parent dedupe | `overlap_dedupe.py` (`dedupe_visual_parents`) | Suppresses a block that is fully, visually explained by a larger "parent" block (e.g. a decorative outline around a table) using **the original, pre-recognition layout blocks** as geometric evidence, since recognition/dedupe shouldn't need to re-derive geometry that layout analysis already captured. |
| Complete-text dedupe | `overlap_dedupe.py` (`dedupe_complete_text`) | Removes a text block fully subsumed by another text block's recognized content. |
| Exact-text dedupe | `exact_text_dedupe.py` | Removes blocks whose final recognized text is byte-for-byte identical to another block's, keeping one. |
| Full-overlap dedupe (opt-in) | `full_overlap_dedupe.py` | A stricter, all-categories pass used **instead of** the above when `pipeline.full_overlap_dedupe` is enabled: absorb fully-contained boxes into their outer box first, then resolve any remaining overlap by keeping the higher-confidence (`layout_score`) block. |

`orchestrator._dedupe_full_page` coordinates the interaction between the
visual-parent pass and the full-overlap pass when both are relevant: a
parent block's "I fully explain my children" proof can become invalid if one
of those children gets removed by a later pass, so the orchestrator re-runs
`dedupe_visual_parents` once more after `dedupe_full_overlaps`, restoring the
original (non-merged) blocks if the parent's coverage claim no longer holds.

## Where to go next

[Module-by-Module Reference](./module-reference.md) is a flat index of every
module mentioned across this book, if you want a quick "what's in this file"
lookup instead of reading top-to-bottom.
