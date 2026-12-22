"""Write a compressed, self-contained copy of the warehouse to deploy/nfl.sqlite.gz for hosting.

    PYTHONPATH=src:. python scripts/export_snapshot.py
"""
from __future__ import annotations

import gzip
import shutil
import sqlite3
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src")]

from nfl_analytics.config import get_settings  # noqa: E402


def main() -> int:
    wh = get_settings().warehouse_path
    if not wh.exists():
        print(f"no warehouse at {wh}; run the build first", file=sys.stderr)
        return 1
    out = ROOT / "deploy" / "nfl.sqlite.gz"
    out.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as d:
        copy = Path(d) / "nfl.sqlite"
        with sqlite3.connect(wh) as con:
            con.execute(f"VACUUM INTO '{copy}'")  # consistent copy, WAL folded in
        with sqlite3.connect(copy) as con:
            con.execute("PRAGMA journal_mode=DELETE")
        with open(copy, "rb") as src, gzip.open(out, "wb", compresslevel=9) as dst:
            shutil.copyfileobj(src, dst, length=1 << 20)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
