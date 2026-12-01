# Introduction

This guide is for developers who are comfortable with a statically-typed, compiled
ecosystem (.NET/C#, Rust) but have little or no prior exposure to Python. It explains
just enough Python to read this codebase, how the project is laid out, how the
pieces fit together at runtime, and how to actually start the services on your
machine.

It is **not** a Python tutorial and **not** API reference documentation for OXR's
HTTP API (see the main [README](../../README.md) and [FAQ](../FAQ.md) for that).
It is a map, written by and for people reading this specific repository for the
first time.

## What is OXR?

OXR ("Optical Everything Recognition") is a document parsing system. You send it a
PDF or image, and it returns structured Markdown/JSON describing the document:
paragraphs, tables, formulas, figures, code blocks, etc., each with a bounding box
and reading order.

At a very high level the system is split into three independently-run services:

1. A **Layout Analysis** model (a PyTorch computer-vision model, in
   `services/layout_analyze`) — finds regions on the page and classifies them
   ("this is a Table", "this is a Title", ...).
2. The **OXR model** itself, served behind an OpenAI-compatible HTTP API (via
   vLLM) — reads the pixels inside each region and recognizes its content
   (plain text, LaTeX, HTML table, SMILES, ...), and can also determine reading
   order.
3. The **OXR server** (`oxr/`, this repository's main Python package) — a FastAPI
   application that decodes the uploaded file into page images, calls the two
   model services above, stitches the results back together, and returns
   Markdown/JSON to the caller.

This book mostly concerns itself with piece 3, the `oxr/` package, since that is
the orchestration code — the "business logic" — of the project. The model
services are largely self-contained ML inference servers and are covered only
at the level of "how do I start them".

## How to use this book

- If you've never read Python before, start with
  [Python Crash Course for .NET / Rust Developers](./python-primer.md).
- If you just want to get something running, skip ahead to
  [Running the Project](./running/prerequisites.md).
- If you want to understand how a request flows through the code, read
  [Architecture](./architecture/overview.md).

This documentation describes the state of the code as checked into this
repository; it is maintained by hand (there is no generated API doc tooling
configured for this project), so if you change the architecture, please update
the relevant page too.
