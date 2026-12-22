"""Hosted deploys (Streamlit Community Cloud): unpack the committed warehouse snapshot.

The repo never tracks data/ (it is git-ignored). For hosting, a compressed copy of the warehouse is
published at deploy/nfl.sqlite.gz (by scripts/export_snapshot.py, run daily by the refresh-live workflow).
On start, if there is no local warehouse, this unpacks it. A warehouse you built yourself with `make build`
is never overwritten: only a warehouse that was itself unpacked from a snapshot (marker file present) is
replaced when a newer snapshot arrives.
"""
from __future__ import annotations

import gzip
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SNAPSHOT = ROOT / "deploy" / "nfl.sqlite.gz"


def _snapshot_id(p: Path) -> str:
    st = p.stat()
    return f"{st.st_size}:{int(st.st_mtime)}"


def ensure_warehouse(warehouse: Path) -> bool:
    """Returns True if a snapshot was unpacked on this call."""
    if not SNAPSHOT.exists():
        return False
    marker = warehouse.with_name(warehouse.name + ".snapshot")
    sid = _snapshot_id(SNAPSHOT)
    if warehouse.exists() and (not marker.exists() or marker.read_text().strip() == sid):
        return False  # locally built warehouse, or already current
    warehouse.parent.mkdir(parents=True, exist_ok=True)
    tmp = warehouse.with_name(warehouse.name + ".tmp")
    with gzip.open(SNAPSHOT, "rb") as src, open(tmp, "wb") as dst:
        shutil.copyfileobj(src, dst, length=1 << 20)
    for stale in (Path(str(warehouse) + "-wal"), Path(str(warehouse) + "-shm")):
        stale.unlink(missing_ok=True)
    tmp.replace(warehouse)
    marker.write_text(sid)
    return True
