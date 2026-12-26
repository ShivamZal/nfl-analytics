"""SQLite warehouse helpers.

Why SQLite: zero-ops, single file, ACID, ships with Python, and fast enough for
~150k plays + ~60k player-games. The SQL used here is portable; swapping in
DuckDB/Postgres later only touches this module.

Table families
  dim_*       rebuilt each run from the latest raw snapshots (idempotent)
  fact_*      rebuilt each run from the latest raw snapshots (idempotent)
  snap_*      APPEND-ONLY history: predictions, odds, live scores (never rebuilt)
  meta_*      build runs, data checks, model evaluation
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

APPEND_ONLY_TABLES = {
    "snap_game_predictions", "snap_prop_predictions", "snap_odds_game", "snap_odds_props",
    "snap_live_scores", "snap_api_usage", "meta_build_runs",
}


@contextmanager
def connect(path: Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(path, timeout=30)
    try:
        con.execute("PRAGMA journal_mode=WAL")  # dashboard can read while pipeline writes
        con.execute("PRAGMA synchronous=NORMAL")
        yield con
        con.commit()
    finally:
        con.close()


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        s = out[c]
        if isinstance(s.dtype, pd.DatetimeTZDtype) or pd.api.types.is_datetime64_any_dtype(s):
            out[c] = s.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        elif s.dtype == object and len(s) and s.map(lambda v: isinstance(v, (dict, list))).any():
            out[c] = s.map(lambda v: json.dumps(v) if isinstance(v, (dict, list)) else v)
        elif pd.api.types.is_bool_dtype(s):
            out[c] = s.astype(int)
    return out.replace({np.inf: np.nan, -np.inf: np.nan})


def write_table(con: sqlite3.Connection, name: str, df: pd.DataFrame, *, mode: str = "replace",
                indexes: list[tuple[str, ...]] | None = None) -> int:
    if mode == "replace" and name in APPEND_ONLY_TABLES:
        raise ValueError(f"{name} is append-only; refusing to replace history")
    df = _clean(df)
    if mode == "append" and table_exists(con, name):
        existing = {r[1] for r in con.execute(f'PRAGMA table_info("{name}")')}
        for col in df.columns:
            if col not in existing:  # schema evolution: add new nullable columns
                con.execute(f'ALTER TABLE "{name}" ADD COLUMN "{col}"')
    df.to_sql(name, con, if_exists=mode, index=False, chunksize=5000)
    for cols in indexes or []:
        idx = f"ix_{name}_{'_'.join(cols)}"
        col_sql = ", ".join(f'"{c}"' for c in cols)
        con.execute(f'CREATE INDEX IF NOT EXISTS "{idx}" ON "{name}" ({col_sql})')
    return len(df)


def read_sql(con: sqlite3.Connection, sql: str, params: tuple | dict | None = None) -> pd.DataFrame:
    return pd.read_sql_query(sql, con, params=params)


def table_exists(con: sqlite3.Connection, name: str) -> bool:
    row = con.execute("SELECT 1 FROM sqlite_master WHERE type IN ('table','view') AND name=?",
                      (name,)).fetchone()
    return row is not None
