"""Run with python -m tools.agent_runtime from the NABT source checkout."""
from pathlib import Path
import sys

# The installed project uses src-layout; this source-only application also
# works before pip installation. The location is host-owned and fixed.
_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(_ROOT / "src"))

from .cli import main

raise SystemExit(main())
