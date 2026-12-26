# Architecture

```mermaid
flowchart LR
    subgraph Sources
        NV[nflverse release files<br/>pbp, stats, schedules,<br/>rosters, injuries, snaps]
        OA[The Odds API v4<br/>lines, props, scores<br/>key required]
    end
    subgraph Ingest
        SN[(Raw snapshots<br/>immutable, sha256,<br/>manifest.jsonl)]
    end
    subgraph Build["pipelines/build.py"]
        V[Validate<br/>schema, keys,<br/>reconciliation, freshness]
        T[Transform<br/>dim_game, fact_team_game,<br/>fact_player_game]
        F[Features<br/>pregame ratings,<br/>player form, opponent]
        M[Models<br/>walk-forward backtest,<br/>live predictions]
    end
    subgraph Warehouse["SQLite warehouse"]
        D1[dim_* / fact_* / feat_*<br/>rebuilt each run]
        D2[snap_* append-only<br/>predictions, odds, scores]
        D3[meta_*<br/>builds, checks, evals]
    end
    APP[Streamlit dashboard<br/>read-only]
    NV --> SN
    OA -->|pipelines/odds.py<br/>budget-guarded| SN
    SN --> V --> T --> F --> M
    T --> D1
    M --> D2
    V --> D3
    M --> D3
    OA -.normalized.-> D2
    D1 --> APP
    D2 --> APP
    D3 --> APP
```

## Design decisions

| Decision | Why | Trade-off / upgrade path |
|---|---|---|
| nflverse release files over scraping | Public, documented, versioned, used across the NFL analytics community; includes nflfastR EPA/WP | Nightly cadence, not live |
| Byte-exact raw snapshots + manifest | Reproducibility and point-in-time audits: every build and prediction records the snapshot IDs it used | Disk grows; unchanged downloads are deduplicated by SHA-256 |
| SQLite warehouse | Zero-ops, one file, ACID, WAL lets the dashboard read while the pipeline writes | Swap `warehouse/db.py` for DuckDB/Postgres if data or concurrency grows |
| Derived tables rebuilt, history tables append-only | Stat corrections flow through automatically; forecasts and odds are never rewritten after the fact | `write_table` refuses to replace append-only tables |
| Dashboard never calls APIs | Page views cannot burn odds credits; one place enforces rate limits | Freshness depends on the scheduler running |
| Pandas + scikit-learn | Data fits in memory (~100k plays/season); transparent models are the right first step | Polars is a drop-in speedup for transforms if needed |
| Walk-forward evaluation with week-block bootstrap | Mirrors how forecasts are used; weeks are the natural correlation unit | Wide intervals with ~285 test games |

## Point-in-time reconstruction

* `data/raw/manifest.jsonl` stores every fetch (URL, sha256, bytes, `fetched_at_utc`, `changed`).
* `SnapshotStore.latest(source, dataset, partition, as_of=...)` returns what we had at any moment.
* `snap_game_predictions` / `snap_prop_predictions` store `predicted_at_utc`, `data_cutoff_utc` (latest completed game used),
  `snapshot_ids`, `model_version`, hyperparameters and an `input_hash`. A new row is appended only when inputs change.
* `snap_odds_*` rows keep both our `fetched_at_utc` and the book's `last_update`.
* The dashboard only treats a snapshot as a pregame forecast if `predicted_at_utc < kickoff_utc`.

## Refresh cadence (scheduler)

| Job | Default cadence | Limit it respects |
|---|---|---|
| Stats build (no backtest) | hourly on game days, 6 h otherwise | nflverse pbp updates nightly; schedules every 5 min |
| Full build with backtest | daily 08:00 UTC | CPU only |
| Odds (lines + props) | `ODDS_MIN_REFRESH_MINUTES` (60) | monthly credit budget + provider remaining header |
| Live scores | every 5 min, only inside a game window | 1-2 credits per call |
