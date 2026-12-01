# Run It Locally, Step by Step

Both options below assume you've already downloaded the model weights as
described in [Prerequisites & Services](./prerequisites.md).

## Option A — Docker (recommended)

One container runs all three services together, supervised by
`docker/allinone_entrypoint.py`.

```bash
docker build -f docker/Dockerfile.allinone -t oxr-1.0 .

docker run --rm --gpus all --ipc=host \
  -p 127.0.0.1:8000:8000 \
  -v "$PWD/models/OXR-1.0:/models/oxr-model:ro" \
  oxr-1.0
```

Wait for the startup logs to show all services are ready — first boot can be
slow (the default startup timeout is 900 seconds). Then open:

- `http://localhost:8000/demo` — the bundled visual demo UI
- `http://localhost:8000/docs` — the FastAPI-generated interactive API docs

## Option B — From source (useful when developing `oxr/` itself)

Run all commands from the repository root. Start the two model services
*first*, since the `oxr` server depends on both being reachable; it refuses
to start otherwise (`Settings.validate_for_server()` in
`oxr/config/settings.py` requires both model URLs to be set).

### 1. OXR Model Service (port 8080)

Served via vLLM, using an out-of-tree plugin shipped alongside the model
weights — no recompilation needed.

```bash
# pip install vllm==0.25.1 transformers==5.13.1

MODEL_PATH="$PWD/models/OXR-1.0" \
  bash services/oxr/start_vllm.sh \
  --gpu-memory-utilization 0.70 --max-num-seqs 16
```

### 2. Layout Analysis Model Service (port 8081)

This is the separate Python project at `services/layout_analyze/` (its own
`requirements.txt`, not the root `pyproject.toml`).

```bash
# pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
# pip install -r services/layout_analyze/requirements.txt

MODEL_PATH="$PWD/models/OXR-1.0/layout_analysis/last.pth" \
DFINE_DEVICE=cuda \
  python -m uvicorn dfine_la.api:app \
  --app-dir services/layout_analyze \
  --host 127.0.0.1 --port 8081 --workers 1
```

### 3. The OXR server itself (port 8000) — this repo's `oxr` package

Copy `config.example.yaml` to `config.yaml` and point
`layout_analyze_model.url` / `oxr_model.url` at the two services you just
started (defaults in the example file already match `127.0.0.1:8081` /
`127.0.0.1:8080/v1`).

```bash
# install this package and its dependencies (editable install is convenient
# for development, since changes under oxr/ take effect without reinstalling)
pip install -e .

oxr serve --config config.yaml --host 127.0.0.1 --port 8000 --workers 1
```

`oxr serve` is defined in `oxr/cli/cmd_serve.py`: it loads `config.yaml` (if
given), applies any `--option` overrides on top, validates the result, writes
it into `OXR__...` environment variables (because settings are re-read from
the environment by Pydantic once `uvicorn.run` forks/starts workers), and
finally calls `uvicorn.run("oxr.server.app:app", ...)`. `--workers` must be
`1` — this process keeps the async-task queue for `/parse/async` in memory
(`oxr/server/queue/memory_store.py`), so a second worker process would see an
empty, separate queue.

Once all three are running, open the same `/demo` and `/docs` URLs as in
Option A, or send a request directly (see
[Anatomy of a Parse Request](../architecture/request-lifecycle.md)):

```bash
curl --fail-with-body http://localhost:8000/v1/parse/sync \
  -F 'file=@document.pdf' \
  -F 'api_key=dummy' \
  -F 'output_formats=markdown' \
  -F 'output_formats=json'
```

## Running just the test suite (no model services needed)

If you only want to iterate on `oxr/` code and don't have GPUs available, you
don't need any of the above — the test suite mocks out the model/layout
clients. See [Tests & How to Read Them](../appendix/testing.md):

```bash
pip install -e . pytest
pytest
```

(Tests drive async code with plain `asyncio.run(...)` calls rather than a
pytest-asyncio plugin, so no extra test-runner plugin is required.)
