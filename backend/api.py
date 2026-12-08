#!/usr/bin/env python3
"""Local HTTP API entrypoint for uploading clips and running WicketTracker analytics."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.api_server import RequestHandler, configure_data_dir, main  # noqa: E402

__all__ = ["RequestHandler", "configure_data_dir", "main"]

if __name__ == "__main__":
    main()
