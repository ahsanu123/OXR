# Python Crash Course for .NET / Rust Developers

This page translates Python concepts you'll see throughout `oxr/` into terms
from C#/.NET and Rust. It is not exhaustive — just enough to stop being
surprised by this codebase.

## Packages, modules, and imports

A Python **file** is a *module*. A **directory** containing an `__init__.py`
file is a *package* (roughly: a namespace, similar to a C# namespace or a Rust
module declared via `mod`). You'll see empty `__init__.py` files all over this
repo, e.g. `oxr/pipeline/__init__.py` — their only job is to mark the
directory as importable; they don't need to contain code.

```python
# oxr/server/routes.py
from oxr.pipeline.orchestrator import process_document
```

This is conceptually `using Oxr.Pipeline.Orchestrator;` in C#, or
`use crate::pipeline::orchestrator::process_document;` in Rust. There is no
separate build/compile step that resolves this ahead of time — imports are
resolved when the module is first executed (Python is interpreted, not
compiled to a binary).

There is no project file equivalent to a `.csproj` or `Cargo.toml` per
sub-folder: the whole repository is one Python *distribution*, described by
the single `pyproject.toml` at the root (see
[Project Structure Map](./project-structure.md)).

## Virtual environments instead of per-project package caches

Rust's Cargo and .NET's NuGet both scope dependencies per-project
automatically. Python instead relies on **virtual environments** ("venvs"): an
isolated copy of the Python interpreter plus a `site-packages` directory where
`pip install` puts things. If you don't activate (or otherwise select) a venv,
`pip install` affects your whole machine's Python installation, which is
exactly the footgun it sounds like.

You do **not** need to set one up to simply read this code. You only need one
if you want to run the server or its tests locally (see
[Running the Project](./running/prerequisites.md)).

## Indentation is syntax, not style

There are no braces. The block structure of `if`/`for`/`def`/`class`/etc. is
defined entirely by indentation. This is enforced by the interpreter, not a
linter — inconsistent indentation is a syntax error.

```python
def _ensure_supported_workers(workers: int) -> None:
    if workers != 1:
        raise typer.BadParameter(...)
```

## Type hints: optional, not load-bearing at runtime

Python is dynamically typed. The `: int`, `-> None`, `Optional[str]` style
annotations you'll see everywhere (e.g. in
`oxr/cli/cmd_serve.py`, `oxr/pipeline/models.py`) are **type hints**: they
document intent and are checked by external tools (type checkers, IDEs), but
**the interpreter does not enforce them at runtime** by default. A function
annotated `-> int` can still return a string and Python will not complain.
Think of them as a lighter-weight, erased-at-runtime version of C#/Rust's type
system — useful for reading the code, not a correctness guarantee.

`Optional[str]` means "a `str`, or `None`" — equivalent to C#'s `string?` or
Rust's `Option<String>`, except nothing stops you from forgetting to check for
`None`; there's no compiler to catch it.

## `dataclasses`: plain structs with generated boilerplate

`@dataclass` auto-generates `__init__`, `__repr__`, and `__eq__` for a class
that's mostly just a bag of fields — similar to a C# `record` or a Rust
`struct` with `#[derive(Debug, PartialEq)]`. See `oxr/pipeline/models.py`:

```python
@dataclass
class Block:
    idx:     int
    type:    BlockType
    bbox:    list[float]
    content: str
    format:  ContentFormat
    text_before: str = ""
    text_after: str = ""
```

This is the single most important data structure in the pipeline — see
[The Recognition Pipeline](./architecture/pipeline-stages.md).

## `Enum`: same idea as C#/Rust enums, but can carry string values

```python
class BlockType(str, Enum):
    TEXT  = "Text"
    TITLE = "Title"
    ...
```

`class BlockType(str, Enum)` makes each member also *be* a `str` (so
`BlockType.TEXT == "Text"` is true, and it serializes to JSON as `"Text"`
without extra code). There's no Rust/C# equivalent of inheriting from both a
primitive and an enum base; just know that these enum members can be compared
to and used as plain strings.

## Pydantic models: typed DTOs with runtime validation

Plain dataclasses don't validate anything. For data coming from the outside
world (HTTP bodies, YAML config files), this project uses
[Pydantic](https://docs.pydantic.dev/) `BaseModel`/`BaseSettings` classes
instead, e.g. `oxr/config/settings.py` and `oxr/server/schemas.py`. These
*do* validate and coerce types at runtime (closer to what you're used to from
.NET model binding, or `serde` + manual validation in Rust):

```python
class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = Field(default=8000, gt=0, le=65535)
```

Constructing `ServerConfig(port="not a number")` raises a `ValidationError` at
runtime. `BaseSettings` (used by the top-level `Settings` class) additionally
knows how to populate itself from environment variables — see
[Configuration Reference](./running/configuration.md).

## `self`, not an implicit `this`

Instance methods always take the instance explicitly as their first
parameter, conventionally named `self`:

```python
class OXRModelClient:
    def __init__(self, config: Optional[OXRModelConfig] = None):
        self._config = config
```

There's no implicit `this`; `self` is just a regular parameter name (by
convention, always first, always called `self`).

## No access modifiers — underscore prefix is a convention

Python has no `private`/`public`/`internal` keywords. A single leading
underscore (`_config`, `_request_block`) signals "internal, don't touch it
from outside this module/class" by convention only — it is not enforced by
the interpreter.

## Decorators: attributes that wrap a function

`@dataclass`, `@staticmethod`, `@app.get("/demo")`,
`@asynccontextmanager` — the `@name` syntax above a function or class is a
**decorator**: it's a function that takes the thing below it and returns a
(possibly wrapped) replacement. It's similar in spirit to a C# attribute that
actually does something at runtime (e.g. an ASP.NET Core `[HttpGet]`
attribute wiring up routing), or Rust proc-macro attributes:

```python
@router.post("/parse/sync", response_model=SyncParseResponse)
async def parse_sync(...):
    ...
```

Here `@router.post(...)` registers `parse_sync` as the handler for
`POST /parse/sync` in FastAPI's routing table — see
`oxr/server/routes.py`.

## `async`/`await`: cooperative concurrency, single-threaded by default

This codebase is built almost entirely on `asyncio`. The mental model is the
closest to C#'s `async`/`await` with a single-threaded `SynchronizationContext`,
or Rust's `async`/`.await` with a single-threaded executor (like `tokio`
configured with `worker_threads = 1`): one event loop, cooperative scheduling,
no implicit parallelism. An `async def` function is a coroutine; calling it
doesn't run it, it returns an awaitable that must be `await`-ed (or scheduled
as a `Task`) to actually execute.

```python
async def process_document(file_bytes: bytes, file_name: str, ...) -> Dict[str, Any]:
    images = await asyncio.to_thread(_decode_document_images, file_bytes, file_name)
    ...
```

- `asyncio.to_thread(...)` offloads a blocking, CPU-bound call (here, decoding
  a PDF with OpenCV) to a worker thread so it doesn't block the event loop —
  conceptually like `Task.Run(...)` in C#, or `spawn_blocking` in Tokio.
- `asyncio.create_task(...)` / `asyncio.gather(...)` start coroutines running
  concurrently and wait for them all — like `Task.WhenAll` or
  `futures::join_all`. This project wraps that pattern in its own helper,
  `gather_cancel_on_error` (`oxr/pipeline/concurrency.py`), which additionally
  cancels sibling tasks as soon as one fails, instead of waiting for all of
  them to finish first.
- `asyncio.Semaphore(n)` limits how many coroutines can hold a permit at
  once — the same idea as .NET's `SemaphoreSlim` or Rust's
  `tokio::sync::Semaphore`. You'll see these used throughout
  `oxr/pipeline/*` to cap concurrent HTTP calls to the model services (see
  `oxr_model.max_concurrency` / `layout_analyze_model.max_concurrency` in
  [Configuration Reference](./running/configuration.md)).

There is **no preemptive multithreading** happening inside a single OXR
server process for request handling; concurrency comes from overlapping I/O
waits (HTTP calls to the model services), not from running Python bytecode on
multiple CPU cores simultaneously. This is why `--workers` for `oxr serve` is
restricted to `1` (see `oxr/cli/cmd_serve.py`) — this server keeps its task
queue in process memory, so running multiple worker processes would give you
one queue per process instead of one shared queue.

## Context managers: `with`/`async with` instead of `IDisposable`/`Drop`

```python
async with sem:
    payload = await client.request_batch(encoded_images)
```

`with`/`async with` guarantee a cleanup step runs even if the block raises —
like a C# `using` block, or relying on Rust's `Drop` for an RAII guard.
`async with semaphore:` acquires the semaphore permit on entry and releases it
on exit, exception or not.

## List/dict comprehensions

```python
pages_blocks = [
    [block for block in blocks if block.type not in filtered_types]
    for blocks in pages_blocks
]
```

Read inside-out, right-to-left: for each `blocks` in `pages_blocks`, keep each
`block` in `blocks` where the condition holds, and collect each resulting list
into a new outer list. It's the inline equivalent of chaining LINQ's
`.Select()`/`.Where()` in C#, or `.iter().filter(...).map(...).collect()` in
Rust — just with its own bracket-based syntax instead of fluent method calls.

## f-strings

```python
f"Layout analysis failed for batch {batch_index} after {config.retry_times} attempts"
```

An `f"..."` string interpolates `{expression}` inline — equivalent to C#'s
`$"..."` interpolated strings. There's no direct built-in equivalent to Rust's
`format!` macro check at compile time; mismatched placeholders are a runtime
concern (though in practice they're just string formatting, so they rarely
fail outright).

## Duck typing, no interfaces

Python doesn't have interfaces/traits in the Rust/C# sense. Code generally
relies on an object simply having the methods/attributes used on it ("if it
quacks like a duck..."). You will see type hints like `LayoutAnalyzeClient`
used as if they were an interface, but nothing stops you from passing in any
object with a compatible shape — there's no structural or nominal interface
check performed by the interpreter.

## Where to go next

Now that the syntax isn't a barrier, move on to
[Project Structure Map](./project-structure.md) to see how these pieces are
organized on disk.
