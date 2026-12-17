# Portfolio description and interview notes

## One-paragraph description (resume / GitHub / LinkedIn)

**NFL Analytics & Prediction Platform** - Built an end-to-end sports analytics system in Python that ingests nflverse
play-by-play, player, roster, injury and snap data into immutable, SHA-256-versioned snapshots, validates it with
schema/key/reconciliation/freshness checks, and models it in a SQLite warehouse. Engineered leakage-safe pregame features
(shrunk exponentially-weighted team, QB and player ratings) and evaluated game-outcome and player-prop models with
week-by-week walk-forward backtests, log loss, Brier score, calibration and block-bootstrap confidence intervals against
a sportsbook-line benchmark. Delivered a 7-page Streamlit dashboard with forecasts, margin/total distributions,
prop over/under probabilities, model-vs-market comparisons (budget-guarded Odds API integration), and data-freshness
monitoring.

**Resume bullets (pick 2-3):**
* Built a reproducible NFL data pipeline (nflverse -> timestamped raw snapshots -> validated SQLite warehouse) with 15+
  automated data-quality checks and point-in-time reconstruction of every forecast's inputs.
* Developed leakage-safe game and player-prop models evaluated by walk-forward backtesting; the EPA-based model beat a
  home-field baseline by 0.058 log loss (90% CI 0.031-0.085) on the held-out 2025 season and was benchmarked honestly
  against closing-style market lines.
* Designed a key-number-aware discrete margin distribution (iterative proportional fitting on 20+ seasons) that yields
  realistic tie and push probabilities for spreads and totals.
* Shipped a Streamlit dashboard (7 pages, auto-refresh, stale-data states) and a rate-limited Odds API client that
  enforces a monthly credit budget and stores odds as append-only timestamped history.

## 60-second interview explanation

"I wanted a tool I would actually use for NFL games and player props, so I treated it like a production data product.
Data comes from nflverse, the community-maintained NFL data releases. Every download is saved byte-for-byte with a
checksum and timestamp, so I can rebuild exactly what I knew before any game. A build validates the data - unique keys,
scores reconciling between play-by-play and schedules, player yards summing to team yards, injury-report freshness -
then builds team-game and player-game tables.

For modeling, the main risk is leakage, so every feature is a pregame rating computed only from earlier games, and I
have unit tests that perturb future games and assert the features don't move. I evaluate with walk-forward backtests:
each week is predicted by a model trained only on prior weeks, tuned on 2024 and reported on 2025.

The honest result: my EPA ridge model clearly beats naive baselines but does not beat the market line, which is what you
should expect from public stats with two seasons of history. So the dashboard shows both, and I don't make profitability
claims. I also found that NFL margins need special handling - 3 and 7 are far more common and ties are rare - so I
built a key-number-adjusted distribution that gives realistic push probabilities."

## Likely questions and grounded answers

**Why not just use accuracy?** Accuracy ignores confidence. Log loss and Brier reward calibrated probabilities; a
calibration curve shows whether "70%" really happens 70% of the time. For betting-style decisions, calibration matters
more than picking winners.

**How do you prevent leakage?** (1) Ratings use strictly earlier kickoffs (`searchsorted(..., side="left")`);
(2) walk-forward retraining per week; (3) hyperparameters picked on a validation season before the test season;
(4) key-number weights estimated only from seasons before the evaluation period; (5) tests that perturb future rows.
The test suite actually caught a subtle leak: the first games in the dataset used a full-sample league mean as the
prior. Now the prior is NaN until data exists.

**Why does the market beat your model?** Lines aggregate injury news, depth-chart changes, weather and sharp money.
The nflverse lines are also likely near-closing, i.e. the most informed version. My market-informed ridge was within
noise of the market (difference 0.008, CI crosses zero). The value of the football-only model is transparency and a
second opinion, not a guaranteed edge.

**Why SQLite?** Data is small (hundreds of thousands of rows), I want zero ops and a single file the dashboard can read
while the pipeline writes (WAL mode). The SQL is portable to DuckDB/Postgres.

**How are prop probabilities computed?** A projection (shrunk EW form x damped opponent factor; a gradient-boosting
challenger lost on validation) plus a distribution: empirical ratio residuals for yardage (handles skew and zeros),
negative binomial for counts, Poisson for anytime TD. Probability of over/under/push is evaluated at any line.

**How do you compare to sportsbooks?** Convert American odds to implied probability, remove vig proportionally, and
compare to the model's probability excluding pushes (books refund pushes). Edge = model - no-vig.

**What would you do next?** Timestamped historical odds (paid) for a proper betting backtest; injury/depth-chart
impact on usage; weather forecasts; joint margin-total simulation for correlated parlays; a validated in-game model on
a live play-by-play feed.

**What does two seasons of history cost you?** Measured, not guessed: see the extended-history experiment in
model_evaluation.md (same test games, training from 2018).
