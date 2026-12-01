# Summary

[Introduction](./introduction.md)

# Before You Start

- [Python Crash Course for .NET / Rust Developers](./python-primer.md)
- [Project Structure Map](./project-structure.md)

# Running the Project

- [Prerequisites & Services](./running/prerequisites.md)
- [Run It Locally, Step by Step](./running/running-locally.md)
- [Configuration Reference](./running/configuration.md)

# Architecture

- [System Overview](./architecture/overview.md)
- [Document → Images → Model → Parsed Result](./architecture/document-to-model-flow.md)
- [Anatomy of a Parse Request](./architecture/request-lifecycle.md)
- [Function-Level Trace: `curl POST /v1/parse/sync`](./architecture/parse-sync-trace.md)
- [The Recognition Pipeline](./architecture/pipeline-stages.md)
- [Module-by-Module Reference](./architecture/module-reference.md)

# Porting OXR to Rust

- [Overview: Why Candle, Clap, and Axum](./porting-to-rust/overview.md)
- [Crate Layout](./porting-to-rust/crate-layout.md)
- [Fetching the Model](./porting-to-rust/fetching-weights.md)
- [Preprocessing](./porting-to-rust/preprocessing.md)
- [Model Port: Vision + Text + Fusion](./porting-to-rust/model-port.md)
- [Postprocessing](./porting-to-rust/postprocessing.md)
- [The `clap` CLI](./porting-to-rust/cli.md)
- [The `axum` HTTP API](./porting-to-rust/http-api.md)

# Appendix

- [Tests & How to Read Them](./appendix/testing.md)
- [Glossary](./appendix/glossary.md)
