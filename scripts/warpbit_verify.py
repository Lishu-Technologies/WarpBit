#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone convenience entrypoint for `warpbit-verify`."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_PY_ROOT = _REPO_ROOT / "python"
if str(_PY_ROOT) not in sys.path:
    sys.path.insert(0, str(_PY_ROOT))

from warpbit_runtime.verify import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
