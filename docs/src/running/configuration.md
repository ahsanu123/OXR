# Configuration Reference

Configuration is handled by `oxr/config/settings.py` using
[pydantic-settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/).
There are three layers, applied in this order (later layers win):

1. **Defaults** hard-coded on each `BaseModel` field (e.g. `port: int = 8000`).
2. **A YAML file**, loaded explicitly via `oxr serve --config config.yaml`
   (`Settings.load_from_yaml(...)`).
3. **CLI flags** passed to `oxr serve` (e.g. `--port 9000`), applied last in
   `oxr/cli/cmd_serve.py`.

There is also an environment-variable layer (`OXR__SERVER__PORT`, etc., using
`env_prefix="OXR__"` and `env_nested_delimiter="__"`), but in this codebase
that's used the *other way round*: `oxr serve` **writes** the fully-resolved
settings into `os.environ` before calling `uvicorn.run(...)`, so that once
`uvicorn` imports `oxr.server.app:app` (potentially in a different process),
re-constructing `Settings()` from scratch still picks up the same values.
You generally don't need to set these environment variables yourself; use
the YAML file and/or CLI flags instead.

## `config.example.yaml`

Copy this to `config.yaml` and edit it — every field is commented:

```yaml
server:
  host: 0.0.0.0
  port: 8000
  workers: 1

layout_analyze_model:
  url: http://127.0.0.1:8081
  batch_size: 8
  max_concurrency: 2
  timeout: 60
  retry_times: 2
  score_threshold: 0.5
  nms_iou_threshold: 0.6
  provides_reading_order: false

oxr_model:
  model_name: oxr
  url: http://127.0.0.1:8080/v1
  max_tokens: 8192
  max_concurrency: 16
  timeout: 120
  retry_times: 2

pipeline:
  image_output_dir: outputs
  full_overlap_dedupe: false
  table_image_placeholders: false
  table_image_min_score: 0.5
```

## The four config sections, and what they control

- **`server`** — plain HTTP server settings (`ServerConfig`). `workers` is
  validated to be exactly `1` (`_ensure_supported_workers`, see
  [Run It Locally](./running-locally.md)) because the async task store for
  `/parse/async` lives in process memory and isn't shared across worker
  processes.
- **`layout_analyze_model`** (`LayoutAnalyzeModelConfig`) — everything needed
  to call the Layout Analysis service: its URL, how many pages to batch per
  HTTP request, how many concurrent HTTP attempts are allowed
  (`max_concurrency`, guarded by an `asyncio.Semaphore` in
  `oxr/pipeline/layout.py`), timeouts/retries, and the confidence/NMS
  thresholds used when parsing its response
  (`oxr/pipeline/postprocess/layout_postprocess.py`).
  `provides_reading_order` lets you tell OXR that your layout model already
  returns blocks in reading order, skipping OXR's own reading-order model
  call entirely (see
  [Anatomy of a Parse Request](../architecture/request-lifecycle.md)).
- **`oxr_model`** (`OXRModelConfig`) — the OpenAI-compatible endpoint for the
  OXR recognition/reading-order model: URL, model name, `max_tokens` per
  generation, global `max_concurrency` (shared between recognition and
  reading-order requests via `model_client.get_request_semaphore()`),
  timeout, and retries.
- **`pipeline`** (`PipelineConfig`) — behavioral flags for post-processing,
  not network settings: where to write extracted image assets
  (`image_output_dir`), whether to run the stricter "keep outer box, drop any
  remaining overlap" de-duplication pass (`full_overlap_dedupe`), and whether
  to restore pictures nested inside tables as numbered placeholders
  (`table_image_placeholders`, with a minimum confidence
  `table_image_min_score`). See
  [The Recognition Pipeline](../architecture/pipeline-stages.md).

## URLs are validated eagerly

`LayoutAnalyzeModelConfig.url` and `OXRModelConfig.url` both run through
`_validate_http_url`, which rejects anything that isn't an absolute
`http://`/`https://` URL — you'll get an immediate, clear error instead of a
confusing failure later at request time. Both URLs are also required (not
just well-formed) before the server will actually start serving traffic:
`Settings.validate_for_server()` is called both from `oxr serve` and from the
FastAPI app's `lifespan` startup hook in `oxr/server/app.py`.

## Legacy option names are rejected, not silently ignored

Older flag/env-var names (`--model-url`, `--max-tokens`,
`OXR_MODEL__...`, a top-level `model:` YAML key, etc.) raise a hard error
pointing at the new name, rather than being quietly ignored — see
`LEGACY_OPTION_MIGRATIONS` in `oxr/cli/cmd_serve.py` and
`reject_legacy_model_configuration` in `oxr/config/settings.py`. If you copy
a config from an older version of this project and startup fails with a
migration error, that's why.
