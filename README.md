# NFL Analytics & Prediction Dashboard

Real NFL data (nflverse) -> validated, timestamped pipeline -> leakage-safe features -> walk-forward-evaluated game and
player-prop models -> Streamlit dashboard that refreshes through the week.

**Coverage:** the two most recent completed seasons plus the current season (auto-detected; as of Sept 2026 that is
**2024, 2025, 2026**). Model training history is configurable separately.

> Forecasts are probabilities, not guarantees. Nothing here is betting advice, and no profitability claim is made:
> that would require a backtest on timestamped historical sportsbook prices, which this project does not have by default.

## What works without any API key

| Feature | Status |
|---|---|
| Schedules, scores, rest, venue, roof, time zones, byes, postseason | ✅ nflverse |
| Team stats: points, yards, turnovers, sacks, possession, EPA/play, success rate, pace, pass/run tendency, home/away splits, recent form, opponent strength | ✅ derived from play-by-play |
| Player stats: passing/rushing/receiving, target share, snap share, red-zone opportunities, season totals, per-game, L3/L5/L10 | ✅ (routes run: ❌ not in free data) |
| Injuries / roster status | ✅ nflverse files, freshness-checked every build |
| Pregame game forecasts: predicted score, margin & total distributions, win/tie, spread cover & over/under at the nflverse line or any line you type | ✅ |
| Player prop projections, 80% intervals, over/under/push probabilities at any threshold, anytime-TD probability, descriptive hit rates | ✅ |
| Model performance: walk-forward log loss, Brier, calibration, MAE/RMSE, interval coverage, bootstrap comparisons, live forecast tracking | ✅ |
| Sportsbook lines by book, prop lines, no-vig probabilities, model-vs-market edge, live scores | 🔑 needs `ODDS_API_KEY` (The Odds API). Without it: shown as unavailable, or `make demo-odds` for **clearly labeled synthetic** lines |
| Live in-game win probability | ❌ intentionally not built (no live play-by-play feed + validated in-game model) |

## Quick start (macOS / Linux)

Requires Python 3.10+ and internet access to `github.com` (nflverse release files).

```bash
cd NFL_Analytics            # this folder
make setup                  # venv + dependencies + .env from .env.example
make build                  # ~5-7 min first run: downloads ~50 MB, validates, backtests, predicts
make demo-odds              # optional: synthetic prop lines to explore the props page
make dashboard              # opens http://localhost:8501
```

Without `make`:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env
export PYTHONPATH=src:.
python -m nfl_analytics.pipelines.build
streamlit run dashboard/app.py
```

### Keeping it updated during the week

```bash
make refresh      # new nflverse data + new predictions (no backtest), ~1-2 min
make scheduler    # or leave this running: hourly on game days, odds + live scores within API limits
```

The dashboard polls the warehouse every 60 s and reruns itself when new data lands. Each page shows separate
"last updated" times for stats, schedule/scores, predictions and odds, with stale-data warnings.

### Adding sportsbook odds (optional)

1. Get a key at https://the-odds-api.com (free tier: 500 credits/month; historical odds require a paid plan).
2. Put it in `.env` as `ODDS_API_KEY=...` (never commit `.env`; it is git-ignored).
3. `make odds` (game lines + props for the current week) and, on game days, `make scores`.

Credit math (per provider docs: cost = markets x regions; <=10 bookmakers count as one region):

| Call | Credits |
|---|---|
| game lines (h2h + spreads + totals) | 3 per refresh |
| player props, 7 markets | 7 per game -> ~112 for a 16-game week |
| live scores (with `daysFrom`) | 2 per call |

The free tier covers game lines plus a handful of prop refreshes per month; regular prop use needs a paid tier.
The client enforces `ODDS_MONTHLY_CREDIT_BUDGET` locally before each call and reads the provider's
`x-requests-remaining` header, and `ODDS_MIN_REFRESH_MINUTES` throttles refreshes.

## Repository layout

```
src/nfl_analytics/
  config.py                 settings from env; season detection; masked secrets
  ingest/                   nflverse + The Odds API clients, immutable snapshots, demo lines
  validate/checks.py        schema, keys, domain, reconciliation and freshness checks
  transform/                games, team stats, player stats, IDs, availability
  features/                 leakage-safe pregame ratings (teams, QBs, players, opponents)
  models/                   distributions, game & prop models, backtest, metrics, odds math, market view
  pipelines/                build (batch), odds (API), scheduler (long-running)
  warehouse/db.py           SQLite helpers, append-only guards
dashboard/                  Streamlit app (app.py + views/ + lib/)
tests/                      unit tests + headless dashboard smoke test (Streamlit stub)
docs/                       architecture, data dictionary, model evaluation, limitations, portfolio notes
```

## Tests

```bash
make test     # 30 tests: odds math, distributions, leakage guards, transforms, snapshots, odds pipeline
              # end-to-end (mocked HTTP, budget guard, key never stored), dashboard smoke test
make smoke    # executes all 7 dashboard pages x 19 scenarios against your warehouse with a Streamlit stub
```

## Deployment

* **Local (recommended to start):** `make build && make dashboard`; `make scheduler` in a second terminal.
* **Small VM (persistent history):** `docker compose up -d --build` runs the scheduler and dashboard containers on a
  shared volume, so snapshots and prediction history persist. Put the dashboard behind HTTPS/auth
  (e.g. Caddy + basic auth or Cloudflare Tunnel) and pass `ODDS_API_KEY` via `.env`/secrets, never the image.
* **Streamlit Community Cloud (free, read-only):** the `refresh-live-data` GitHub Action rebuilds the warehouse
  daily and force-pushes `main` + `deploy/nfl.sqlite.gz` to the `live` branch (one commit, so history stays small).
  Deploy the app from branch `live`, main file `dashboard/app.py`; on start it unpacks the snapshot
  (`dashboard/lib/bootstrap.py`) and Streamlit redeploys after every publish. Run the action by hand from the
  Actions tab to refresh sooner. Pregame forecasts carry over because each run starts from the last snapshot.
  No Streamlit secrets are needed: the dashboard never calls external APIs (odds would have to be fetched by the
  workflow, with `ODDS_API_KEY` stored as a GitHub Actions secret).
  To publish a snapshot from your own machine instead: `make build && PYTHONPATH=src:. python scripts/export_snapshot.py`.

## Configuration

See `.env.example`. Key settings: `NFL_CURRENT_SEASON` (override detection), `NFL_HISTORY_START_SEASON`
(training history), `NFL_DISPLAY_TZ`, `ODDS_*`, `NFL_DEMO_ODDS`.

## Documentation

* [Architecture](docs/architecture.md) - flow, design decisions, point-in-time reconstruction
* [Data dictionary](docs/data_dictionary.md) - sources, tables, metric definitions, market math
* [Model evaluation](docs/model_evaluation.md) - methodology, results, the two-season limitation, extended history
* [Limitations](docs/limitations.md)
* [Portfolio & interview notes](docs/portfolio.md)

Data: nflverse (see the nflverse-data repository for license/attribution terms). Odds: The Odds API terms apply.
