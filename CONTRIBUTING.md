# Contributing to WarpBit

Thank you for your interest in contributing to WarpBit.

## Development Setup

```bash
git clone https://github.com/Lishu-Technologies/WarpBit.git
cd WarpBit
pip install --no-build-isolation -e ".[dev]"
warpbit build   # Compiles CUDA (nvcc) or AMD ROCm / Hygon DCU (hipcc) libraries
```

## Running Tests & Linting

Before opening a pull request, ensure pure-CPU tests (including `-O` assertion-free mode) and `ruff` pass cleanly:

```bash
pytest -v tests/unit
python -O -m pytest -v tests/unit
ruff check tests/unit/test_warpbit_cpu.py tests/unit/test_v7_ep_scheduler.py warpbit/cli.py warpbit/kernels.py warpbit/v6/_ext.py warpbit/v7_ep.py
```

If you modify benchmark JSONs under `results/`, regenerate the README figures via:

```bash
python docs/assets/make_figures.py
```

## Pull Request Guidelines

- Keep PRs focused and well-scoped; use conventional commit prefixes (`feat:`, `fix:`, `docs:`, `perf:`, `test:`).
- Report live hardware measurements with explicit GPU model, software versions, run count (`n`), median/IQR, and raw JSON output when proposing performance improvements.
- Respect dual-licensing (`AGPL-3.0-or-later` / `COMMERCIAL_LICENSE.md`) and upstream base-model licenses.
