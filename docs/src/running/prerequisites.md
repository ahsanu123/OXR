# Prerequisites & Services

OXR is not "one program" — it is **three services** that talk to each other
over HTTP. Understand this before trying to run anything:

```text
┌─────────────────┐      ┌───────────────────────┐      ┌──────────────────────┐
│ Layout Analysis  │◄────►│     OXR server        │◄────►│     OXR model         │
│  (PyTorch, port  │      │ (this repo's `oxr`     │      │ (vLLM, OpenAI-compat  │
│   8081 by default)│      │  package, port 8000)   │      │  API, port 8080)      │
└─────────────────┘      └───────────────────────┘      └──────────────────────┘
        ▲                                                         ▲
        └─────────────────── both called by the OXR server ───────┘
```

The **OXR server** (`oxr serve`, i.e. the `oxr/` package covered by this
book) is a pure orchestrator: it does not itself run any ML model. It decodes
your uploaded file into page images and makes HTTP calls out to the other two
services. This means:

- The OXR server has light dependencies (FastAPI, httpx/openai client,
  OpenCV for image decode) and can run on a CPU-only machine.
- The other two services need a GPU and model weights, and are what actually
  consume `models/OXR-1.0` downloaded from Hugging Face / ModelScope.

## Hardware/software, per the README

```text
Operating system: Linux
GPU: NVIDIA (with BF16 support)
Driver: NVIDIA driver (compatible with CUDA 13.0)
Python: 3.12 (for model downloads / running from source)
GPU memory to get started: 24GB on a single GPU (for low-concurrency testing)
Recommended GPU memory: ≥48GB on a single GPU (for long documents / higher concurrency)
```

If you just want to read/modify the `oxr/` orchestration code (not actually
run inference), you don't need a GPU at all — you can point
`oxr_model.url` / `layout_analyze_model.url` at mock/test servers, which is
exactly what the test suite in `tests/` does (see
[Tests & How to Read Them](../appendix/testing.md)).

## Two ways to run it

1. **Docker (recommended by the project)** — one image bundles all three
   services and is the fastest path to a working demo. See
   [Run It Locally, Step by Step](./running-locally.md) → "Option A".
2. **From source** — start each of the three services yourself, in separate
   processes/virtual environments, which is more transparent for development
   on the `oxr/` package itself. See "Option B" on the same page.

Either way, you first need the model weights:

```bash
git clone https://github.com/SoMarkAI/OXR.git
cd OXR

# pip install -U huggingface_hub
hf download SoMarkAI/OXR-1.0 --local-dir ./models/OXR-1.0

# or using ModelScope
# pip install -U modelscope-hub
# modelscope download SoMark/OXR-1.0 --local_dir ./models/OXR-1.0
```

This downloads both the OXR model weights and (bundled in the same
repository) the lightweight Layout Analysis model, under
`./models/OXR-1.0/layout_analysis`.
