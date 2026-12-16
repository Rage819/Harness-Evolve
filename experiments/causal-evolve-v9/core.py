"""The plugin core (middleware/v6_plugin.py) loaded as a plain module, so the offline graph builder and the loop use
exactly the code the plugin runs at test time (the middleware file stays a single pinned file in each workspace)."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

_P = Path(__file__).resolve().parent / "middleware/v6_plugin.py"
if "v6_plugin_core" in sys.modules:
    CORE = sys.modules["v6_plugin_core"]
else:
    _spec = importlib.util.spec_from_file_location("v6_plugin_core", _P)
    CORE = importlib.util.module_from_spec(_spec)
    sys.modules["v6_plugin_core"] = CORE
    _spec.loader.exec_module(CORE)
