"""Central paths and runtime constants for the platform.

PROJECT_ROOT is the existing SmallTargetDetect workspace (one level above this
package), so adapters can spawn the science modules with the correct cwd.
"""
from __future__ import annotations

import os
import sys

WEBPLATFORM_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(WEBPLATFORM_DIR)
STORE_DIR = os.path.join(WEBPLATFORM_DIR, "store")
DB_PATH = os.path.join(WEBPLATFORM_DIR, "platform.db")
STATIC_DIR = os.path.join(WEBPLATFORM_DIR, "static")

# Interpreter used to spawn the science-module subprocesses.
PYTHON_EXE = sys.executable or "python"

# Whether to snapshot large raw frame dumps per experiment (default: no — keep
# figures/metrics/reports only, to bound disk use). Adapters tag globs as "bulk".
SNAPSHOT_BULK = os.environ.get("WEBPLATFORM_SNAPSHOT_BULK", "0") == "1"


def ensure_runtime_dirs() -> None:
    os.makedirs(STORE_DIR, exist_ok=True)


LOG_ROOT_DEFAULT = os.path.join(WEBPLATFORM_DIR, "store", "_logs")
