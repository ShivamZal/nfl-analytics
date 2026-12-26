# Limitations and known gaps

## Data
* **nflverse is not live.** Play-by-play and player stats land nightly after game days; schedules/scores every ~5 minutes
  in season. `in_progress` in the dashboard means "kickoff passed, no final yet", not a live feed.
* **Lines in the nflverse schedule** have no documented sportsbook or timestamp. They are used as a benchmark and as
  inputs to the explicitly labeled market-informed model, never for profitability claims.
* **Injuries:** nflverse docs describe the upstream injury feed as unreliable after 2024, although 2025/2026 files are
  published. Each build checks whether the current week's report exists and warns if not. Injury designations only
  exclude `Out` players from prop projections; there is no player-level injury impact model.
* **Routes run, air-yards-per-route, coverage data:** not available in free sources.
* **Weather:** only historical temperature/wind and roof type exist. No forecast feed is integrated, so the total model
  uses `dome` only. (Open-Meteo is a documented free option for a future version.)
* **Data quality:** checks surface small cross-source differences (e.g. a handful of team-games where player passing
  yards do not sum to team passing yards; one game where the final pbp score differs from the schedule). Example of a
  suspicious upstream value: the 2026 Melbourne Cricket Ground game is listed with `roof = dome`.
* **Snap counts** come from PFR and are mapped to GSIS ids; ~0.3% of skill-position rows do not map.

## Modeling
* **Two seasons of history is thin** (see model_evaluation.md). Early-season forecasts for the first season in the
  window collapse to league averages; season-to-season carry-over cannot be tuned without a prior season.
* **Offseason changes** (free agency, coaching, rookies) are invisible to a stats-only model until games are played.
  The market prices them immediately, which is one reason the market benchmark is hard to beat in Week 1.
* **Margin and total are modeled independently.** Their correlation is ignored, so same-game spread + total combos
  (and same-game parlays) should not multiply these probabilities.
* **Player props:** the model conditions on the player playing. Snap-share collapses (injury exits) are excluded from form
  history but remain real outcomes in evaluation. Players who changed teams, rookies, and players with < 3 games are
  flagged or omitted. Correlations between props in the same game are not modeled.
* **Count-market intervals** over-cover (discrete quantiles include their endpoints).
* **Prop probability evaluation** uses pseudo-lines (median of prior 5 games + 0.5), not real sportsbook lines.
* **No in-game model.** The nflfastR win-probability chart on completed games is nflverse's post-game computation.

## Betting-specific
* No profitability claim is possible without timestamped historical prices for the exact markets and books
  (The Odds API historical endpoints on paid plans). The architecture already snapshots odds with timestamps, so a valid
  forward test accumulates automatically once a key is configured.
* Edges shown are model-vs-market probability differences, not expected profits after limits, line movement, or
  correlated exposure.
