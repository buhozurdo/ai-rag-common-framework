# Contributing

Thanks for helping improve AI RAG Common Framework.

## Development setup

```bash
git clone https://github.com/buhozurdo/ai-rag-common-framework.git
cd ai-rag-common-framework
pip install -e ".[dev]"
```

## Running tests

```bash
python -m pytest tests/ -v
python -m pytest tests/ --cov=common_framework   # with coverage
```

Tests for MCP and API features need the `[mcp]` and `[api]` extras (included in `[dev]`).

## Diagnostics

`ai-rag doctor` checks the Python version, settings schema, API keys, local LLM reachability, filesystem write access, memory usage and optional dependencies. Use `--json` for machine-readable output and `--no-network` to skip reachability probes. From source, run `python -m common_framework.cli doctor`.

## Pull requests

1. Fork the repository and create a descriptive branch (`feature/<name>`).
2. Add or update tests and make sure the suite passes.
3. Add an entry to `CHANGELOG.md`.
4. Open a pull request at [GitHub Pull Requests](https://github.com/buhozurdo/ai-rag-common-framework/pulls).

## Reporting issues

Open an issue at [GitHub Issues](https://github.com/buhozurdo/ai-rag-common-framework/issues) with clear reproduction steps, your Python version and the framework version (`ai-rag version`).

Collaboration happens through standard GitHub workflows; no response-time guarantees or private support channels are offered.
