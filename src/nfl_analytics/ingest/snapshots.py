"""Immutable, timestamped raw snapshots with a JSONL manifest.

Layout::

    data/raw/<source>/<dataset>/<partition>/<YYYYmmddTHHMMSSZ>_<sha8>.<ext>
    data/raw/manifest.jsonl      # one record per fetch attempt that returned data

Each manifest record stores the source URL, SHA-256, byte size, fetch time and
whether the content changed since the previous snapshot. Unchanged downloads do
not write a duplicate file; they append a record pointing at the existing file,
so we can still prove *when* we last confirmed the data. This is what lets us
reconstruct exactly what information was available when a prediction was made.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

from nfl_analytics.utils.timeutils import parse_iso, snapshot_stamp, to_iso, utcnow


@dataclass
class SnapshotRecord:
    snapshot_id: str
    source: str
    dataset: str
    partition: str
    url: str
    path: str  # relative to raw_dir
    sha256: str
    bytes: int
    fetched_at_utc: str
    changed: bool
    extra: dict | None = None


class SnapshotStore:
    def __init__(self, raw_dir: Path):
        self.raw_dir = Path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.raw_dir / "manifest.jsonl"

    # ------------------------------------------------------------------ read
    def records(self) -> list[SnapshotRecord]:
        if not self.manifest_path.exists():
            return []
        out = []
        with self.manifest_path.open() as fh:
            for line in fh:
                line = line.strip()
                if line:
                    out.append(SnapshotRecord(**json.loads(line)))
        return out

    def latest(self, source: str, dataset: str, partition: str, as_of: datetime | None = None
               ) -> SnapshotRecord | None:
        """Most recent snapshot, optionally as of a point in time (for backtests/audits)."""
        best = None
        for r in self.records():
            if (r.source, r.dataset, r.partition) != (source, dataset, partition):
                continue
            if as_of is not None and parse_iso(r.fetched_at_utc) > as_of:
                continue
            if best is None or r.fetched_at_utc >= best.fetched_at_utc:
                best = r
        return best

    def abspath(self, rec: SnapshotRecord) -> Path:
        return self.raw_dir / rec.path

    # ----------------------------------------------------------------- write
    def save(self, *, source: str, dataset: str, partition: str, url: str, content: bytes,
             ext: str, extra: dict | None = None, fetched_at: datetime | None = None) -> SnapshotRecord:
        fetched_at = fetched_at or utcnow()
        sha = hashlib.sha256(content).hexdigest()
        prev = self.latest(source, dataset, partition)
        changed = prev is None or prev.sha256 != sha
        if changed:
            rel = Path(source) / dataset / partition / f"{snapshot_stamp(fetched_at)}_{sha[:8]}.{ext}"
            dest = self.raw_dir / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(content)
            tmp.replace(dest)  # atomic on POSIX: never leave half-written snapshots
            rel_path = str(rel)
        else:
            rel_path = prev.path
        rec = SnapshotRecord(
            snapshot_id=f"{source}:{dataset}:{partition}:{snapshot_stamp(fetched_at)}",
            source=source, dataset=dataset, partition=partition, url=url, path=rel_path,
            sha256=sha, bytes=len(content), fetched_at_utc=to_iso(fetched_at), changed=changed,
            extra=extra,
        )
        with self.manifest_path.open("a") as fh:
            fh.write(json.dumps(asdict(rec)) + "\n")
        return rec
