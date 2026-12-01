# Tests & How to Read Them

## Running them

```bash
pip install -e . pytest
pytest
```

No model services, GPUs, or network access are required — every test that
would otherwise need the Layout Analysis or OXR model services replaces the
relevant client method with a fake using `pytest`'s `monkeypatch`, and drives
async code directly with `asyncio.run(...)` (there is no `pytest-asyncio`
plugin configured; `async def` test bodies aren't used, plain `def` tests
call `asyncio.run(some_coroutine())` instead).

```python
# tests/unit/test_layout_pipeline.py
def test_analyze_layouts_passes_configured_score_threshold(monkeypatch):
    async def request_batch(encoded_images):
        return response_for(encoded_images)

    monkeypatch.setattr("oxr.pipeline.layout.layout_client.request_batch", request_batch)
    monkeypatch.setattr(settings.layout_analyze_model, "score_threshold", 0.73)

    result = asyncio.run(analyze_layouts([np.zeros((8, 9, 3), dtype=np.uint8)]))
```

If you're used to .NET's `Moq`/`NSubstitute` or Rust's trait-object test
doubles: Python doesn't need a mocking *framework* for this, because
`monkeypatch.setattr(module_path_as_string, replacement)` can simply swap out
any attribute (a method, a module-level singleton's method, a config value)
at runtime for the duration of one test, then auto-restores it afterward.
There's no interface to implement — the replacement just needs the same
call signature the real code expects (duck typing; see the
[Python primer](../python-primer.md#duck-typing-no-interfaces)).

## Layout, by topic (not 1:1 with `oxr/` files)

Test files are grouped by behavior, which sometimes cuts across module
boundaries — useful to know when looking for "where's the test for X":

- **Pipeline phases**: `test_layout_pipeline.py`, `test_reading_order.py`,
  `test_recognition_routing.py`, `test_xycut_order.py`,
  `test_pipeline_parallelism.py` (concurrency/cancellation behavior of
  `gather_cancel_on_error` across phases).
- **Post-processing**: `test_overlap_dedupe.py`,
  `test_full_overlap_dedupe.py`, `test_cross_category_dedupe.py`,
  `test_exact_text_dedupe.py`, `test_formula_postprocess.py`,
  `test_table_postprocess.py`, `test_table_images.py`,
  `test_text_postprocess.py`, `test_layout_postprocess.py`,
  `test_postprocess_new_types.py` (chemical structure / code block).
- **Assembly**: `test_assembler.py`.
- **HTTP/server layer**: `test_somark_api_contract.py` (validates the
  `/v1/parse/*` request/response shapes against the SoMark-compatible API
  contract), `test_server_lifespan.py`, `test_demo_api.py`,
  `test_demo_pipeline.py`.
- **Config/infra**: `test_queue_and_settings.py`, `test_model_client_options.py`,
  `test_layout_client.py`, `test_model_repository_launcher.py`,
  `test_allinone_entrypoint.py` (Docker all-in-one entrypoint),
  `test_error_propagation.py` (that `PipelineError.public_message` behavior
  stays intact end-to-end), `test_pdf.py`, `test_image_utils.py`.

## `tests/integration/`

Currently empty of Python test modules beyond `__init__.py` at the time of
writing — all current automated coverage lives under `tests/unit/`. If you
add true integration tests (ones that need a real model service running),
this is where they belong.
