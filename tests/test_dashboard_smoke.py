"""Executes every dashboard page headlessly against the built warehouse (skipped if not built)."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not (ROOT / "data" / "warehouse" / "nfl.sqlite").exists(), reason="warehouse not built")
def test_dashboard_pages_execute():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "smoke_dashboard.py")], capture_output=True, text=True,
                       timeout=600)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
