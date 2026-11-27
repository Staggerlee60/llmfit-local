# Contributing to llmfit-local

Thank you for your interest in contributing to **llmfit-local**! Contributions—such as adding new open-weight models to `MODEL_CATALOG`, improving cross-platform GPU/RAM hardware detection, or expanding test coverage—are welcome.

## Local Development Setup

1. Fork and clone the repository:
   ```bash
   git clone https://github.com/staggerlee60/llmfit-local
   cd llmfit-local
   ```

2. Create a virtual environment and install the package in editable mode with dev dependencies:
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate

   pip install -e ".[dev]"
   ```

3. Run the test suite and verify the CLI:
   ```bash
   pytest -v
   llmfit
   ```

## Guidelines & Standards

- **Zero Runtime Dependencies:** Keep `dependencies = []` in `pyproject.toml`. All hardware detection, memory estimation, and CLI formatting must use only the Python 3.10+ standard library.
- **Cross-Platform Compatibility:** Ensure changes work cleanly across **Windows, macOS, and Linux** and save all files as UTF-8 **without** a Byte Order Mark (BOM).
- **Tests Required:** Add or update unit tests in `tests/test_fit.py` for any new hardware parsers, quantization rules, or CLI flags.

## Adding a Model to the Catalog

1. Add a `ModelSpec` entry to `MODEL_CATALOG` in `src/llmfit_local/models.py` with:
   - Verified parameter count (`params_b`)
   - Workload tags (`"general"`, `"coding"`, `"reasoning"`, `"chat"`, `"fast"`)
   - Valid `ollama_tag` and `onnx_repo` identifiers
2. Run `pytest -v` and test `llmfit --params <params_b>` to verify memory and fit-tier estimates.
3. Submit a pull request describing the added model.

## Pull Request Process

1. Create a feature or fix branch from `main` (e.g., `git checkout -b feat/add-qwen3-models`).
2. Make your changes and confirm `pytest -v` passes.
3. Open a pull request against `main` with a clear summary of what changed and why.
