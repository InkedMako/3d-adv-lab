"""Bootstrap helpers for running MMDetection3D + ART on this machine.

Two environment quirks have to be handled before ``mmcv`` can be imported:

* the project's validated ``mmcv`` 2.x lives in ``.deps`` (installed with
  ``pip install --target``), because the user-site ``mmcv`` is 1.7.2 and is
  rejected by ``mmdet`` 3.x;
* ``mmcv.utils.config`` imports ``yapf`` at module import time, and yapf's
  bundled ``lib2to3`` writes a grammar pickle through ``tempfile`` which stalls
  under the restricted sandbox token. The platform never calls
  ``Config.pretty_text``, so a stub is enough.

Keep this module import-light: it must run before ``torch``/``mmcv``.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def install_yapf_stub() -> None:
    if "yapf" in sys.modules:
        return
    yapf = types.ModuleType("yapf")
    yapf.__version__ = "0.0.0-stub"
    yapflib = types.ModuleType("yapf.yapflib")
    yapf_api = types.ModuleType("yapf.yapflib.yapf_api")

    def format_code(*args, **kwargs):  # noqa: ANN002, ANN003
        raise RuntimeError("yapf is stubbed out (only Config.pretty_text uses it)")

    yapf_api.FormatCode = format_code
    yapf.yapflib = yapflib
    yapflib.yapf_api = yapf_api
    sys.modules["yapf"] = yapf
    sys.modules["yapf.yapflib"] = yapflib
    sys.modules["yapf.yapflib.yapf_api"] = yapf_api


def bootstrap() -> Path:
    """Make ``.deps`` and the project root importable, then patch yapf."""
    deps = PROJECT_ROOT / ".deps"
    if deps.is_dir():
        for path in (str(deps), str(PROJECT_ROOT)):
            if path in sys.path:
                sys.path.remove(path)
        sys.path.insert(0, str(deps))
        sys.path.insert(1, str(PROJECT_ROOT))
    elif str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))
    install_yapf_stub()
    return PROJECT_ROOT


bootstrap()
