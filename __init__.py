"""ComfyUI custom node entry point for pixloop (dual-mode CLI + ComfyUI package).

Supports direct `git clone` into `ComfyUI/custom_nodes/ComfyUI-Pixloop` or
`ComfyUI/custom_nodes/pixloop` without requiring `pip install -e .`.
"""

from __future__ import annotations

import sys
from pathlib import Path

__version__ = "0.3.0"

_ROOT = Path(__file__).resolve().parent
_SRC_DIR = _ROOT / "src"
_SRC_PKG_DIR = _SRC_DIR / "pixloop"

# Ensure `src/` is importable when cloned directly into ComfyUI/custom_nodes/.
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

# If ComfyUI loads this repository under the folder name `pixloop`, expose
# `src/pixloop` on this package's `__path__` so `import pixloop.config` resolves.
if "__path__" in globals() and _SRC_PKG_DIR.is_dir():
    if str(_SRC_PKG_DIR) not in __path__:
        __path__.append(str(_SRC_PKG_DIR))

from .comfy_nodes.nodes import (  # noqa: E402
    NODE_CLASS_MAPPINGS,
    NODE_DISPLAY_NAME_MAPPINGS,
)

WEB_DIRECTORY = "./web"

__all__ = [
    "NODE_CLASS_MAPPINGS",
    "NODE_DISPLAY_NAME_MAPPINGS",
    "WEB_DIRECTORY",
    "__version__",
]
