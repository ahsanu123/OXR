# Postprocessing: From Raw Generated Text to Structured Blocks

The model's output, at this point, is just a string — Markdown-ish text, an
HTML table fragment, LaTeX, a code block, or a SMILES string, depending on
which prompt was used for that block (see
[Document → Images → Model → Parsed Result](../architecture/document-to-model-flow.md)
for the full per-`BlockType` prompt table). Turning that string into the
structured output OXR returns is exactly what
`oxr/pipeline/postprocess/*.py` does today — port each module 1:1, keeping
the same file-per-`BlockType` structure so the Rust and Python sides stay
easy to diff against each other.

## Why port module-by-module instead of one big parser

Each Python postprocess module solves one narrow, independent problem (strip
code fences, convert one HTML table dialect to Markdown, clean up LaTeX
delimiters, ...). Keeping that same granularity in Rust means each module:

- is independently unit-testable against the same fixture strings the Python
  tests already use (copy the Python test cases as Rust test cases — they're
  just string-in/string-out assertions),
- can use the narrowest crate for its one job (a tiny `regex` for text
  cleanup doesn't need the same tooling as full HTML table parsing),
- keeps a reviewer's mental model identical across both codebases.

## `oxr-postprocess` crate layout

```text
crates/oxr-postprocess/src/
├── lib.rs             # dispatch by BlockType, same role as layout_postprocess.py
├── text.rs            # plain text cleanup
├── table.rs           # HTML table -> normalized HTML/Markdown
├── formula.rs         # LaTeX cleanup
├── code.rs            # fenced-code-block stripping
├── chemical.rs        # SMILES extraction/cleanup
└── picture.rs         # passthrough / caption handling
```

```rust
// lib.rs — the Rust analog of layout_postprocess.py's dispatch table
pub fn postprocess(block_type: BlockType, raw_text: &str) -> anyhow::Result<String> {
    match block_type {
        BlockType::Text | BlockType::Title | BlockType::ListItem => text::clean(raw_text),
        BlockType::Table => table::parse(raw_text),
        BlockType::Formula => formula::clean(raw_text),
        BlockType::Code => code::strip_fences(raw_text),
        BlockType::ChemicalStructure => chemical::extract_smiles(raw_text),
        BlockType::Picture => picture::passthrough(raw_text),
    }
}
```

## Text (`text_postprocess.py` → `text.rs`)

The Python side mainly strips leading/trailing whitespace, collapses
accidental repeated blank lines, and removes any stray chat-formatting
artifacts the model might echo back. This is squarely `regex` + `String`
method territory in Rust — no special crate needed:

```rust
use regex::Regex;

pub fn clean(raw: &str) -> anyhow::Result<String> {
    let collapse_blank_lines = Regex::new(r"\n{3,}")?;
    let cleaned = raw.trim();
    Ok(collapse_blank_lines.replace_all(cleaned, "\n\n").into_owned())
}
```

## Tables (`table_postprocess.py` → `table.rs`)

This is the module that genuinely needs a real HTML parser, not regex —
the model emits an HTML `<table>` fragment, and the Python side uses an HTML
parsing library to walk `<tr>`/`<td>`/`<th>` (including `colspan`/`rowspan`)
and re-serialize into the cleaned HTML (or Markdown) table OXR returns.
In Rust, reach for `scraper` (built on `html5ever`, the same parser Firefox's
Servo project uses) instead of hand-rolling tag matching with regex — table
HTML is exactly the kind of "looks simple until you hit a real-world
`colspan`" problem regex handles badly:

```rust
use scraper::{Html, Selector};

pub fn parse(raw_html: &str) -> anyhow::Result<String> {
    let fragment = Html::parse_fragment(raw_html);
    let row_sel = Selector::parse("tr").unwrap();
    let cell_sel = Selector::parse("td, th").unwrap();

    for row in fragment.select(&row_sel) {
        for cell in row.select(&cell_sel) {
            let _colspan: u32 = cell.value().attr("colspan")
                .and_then(|v| v.parse().ok()).unwrap_or(1);
            // ... re-assemble into OXR's normalized table representation,
            // matching table_postprocess.py's cell-grid reconstruction.
        }
    }
    todo!("re-serialize the walked grid into OXR's output table format")
}
```

## Formulas (`formula_postprocess.py` → `formula.rs`)

Mostly regex-based cleanup of LaTeX delimiter inconsistencies the model may
emit (e.g. normalizing `\(...\)`/`\[...\]` vs `$...$`/`$$...$$` wrapping,
stripping redundant `\text{}` wrappers) — port each `re.sub(...)` call from
the Python module as one `Regex::replace_all` call in Rust, in the same
order (order matters when regex substitutions can interact).

## Code (`code_postprocess.py` → `code.rs`)

Strips Markdown code fences (```` ``` ````) the model may wrap its own
output in, and detects/normalizes a language hint if present — straightforward
string/regex work, no special crate:

```rust
pub fn strip_fences(raw: &str) -> anyhow::Result<String> {
    let fence = Regex::new(r"(?s)^```[a-zA-Z0-9_+-]*\n(.*?)\n?```$")?;
    Ok(fence.captures(raw.trim())
        .map(|c| c[1].to_string())
        .unwrap_or_else(|| raw.trim().to_string()))
}
```

## Chemical structures (`chemical_structure_postprocess.py` → `chemical.rs`)

Extracts/validates a SMILES string out of the model's raw response (the
model is prompted specifically to emit SMILES for chemical-structure blocks
— see the prompt table in the document-to-model-flow chapter). Python's
postprocessor likely leans on `rdkit` or similar for SMILES validity
checks; if you want equivalent validation in Rust rather than just string
extraction, look at crates like `rdkit`-bindings or treat validation as
optional/best-effort in a first port and revisit once the extraction regex
itself is verified correct.

## Testing strategy

Copy the literal Python test fixtures (input string → expected output
string pairs) from `tests/` into Rust `#[test]` functions in each module.
Since every one of these postprocessors is a pure `&str -> String` function
with no model/tensor dependency, this is cheap, fast-running, and catches
regressions the same way the Python test suite already does — see
[Tests & How to Read Them](../appendix/testing.md) for how the Python
fixtures are organized today.

Next: [The `clap` CLI](./cli.md), where preprocessing → model → postprocessing
get wired into a local, no-HTTP entry point.
