# Data dictionary

All timestamps are UTC ISO-8601 (`...Z`). Team codes are nflverse abbreviations normalized to current franchises
(`OAK->LV`, `SD->LAC`, `STL/LAR->LA`). Player key: nflverse GSIS id (`00-00xxxxx`).

## Sources

| Dataset | URL pattern (nflverse-data releases) | Coverage used | Cadence (nflverse docs) |
|---|---|---|---|
| schedules | `schedules/games.csv` | 1999+ (key-number weights), 2024-2026 dashboard | every 5 min in season |
| pbp | `pbp/play_by_play_{season}.csv.gz` | model seasons | nightly after game days |
| player_week | `stats_player/stats_player_week_{season}.csv.gz` | model seasons | nightly |
| team_week | `stats_team/stats_team_week_{season}.csv.gz` | reconciliation check | nightly |
| snap_counts | `snap_counts/snap_counts_{season}.csv.gz` | model seasons | 00/06/12/18 UTC |
| rosters_weekly | `weekly_rosters/roster_weekly_{season}.csv.gz` | dashboard seasons | daily 07 UTC |
| injuries | `injuries/injuries_{season}.csv.gz` | dashboard seasons | docs say feed unreliable post-2024; freshness-checked |
| players | `players/players.csv.gz` | ID crosswalk (GSIS/PFR/ESPN) | periodic |
| teams | `teams/teams_colors_logos.csv` | names/colors | periodic |
| The Odds API | `/v4/sports/americanfootball_nfl/{events,odds,scores}`, `/events/{id}/odds` | current season only | ~1 min props; ~30 s scores |

## Warehouse tables

### dim_game (one row per game)
| column | definition |
|---|---|
| game_id | nflverse id `YYYY_WW_AWAY_HOME` |
| season, week, game_type | week 19-22 = WC/DIV/CON/SB; `season_type` REG/POST |
| kickoff_utc | `gameday` + `gametime` (US/Eastern per nflverse docs) converted with DST-aware zoneinfo |
| status | `final` (scores published), `in_progress` (kickoff passed < 4.5 h, no final - NOT a live feed), `awaiting_final`, `scheduled` |
| neutral_site | 1 when nflverse `location` = Neutral (international games) |
| result / total | home - away / home + away |
| spread_line / total_line | nflverse schedule lines. Positive spread = home favored. Sportsbook and timestamp are undocumented |
| home_rest / away_rest | days since previous game |
| home_qb_id / away_qb_id | listed starting QB (projected for future games) |

### fact_team_game (one row per team per game)
| column | definition |
|---|---|
| plays | scrimmage plays: `play_type in (pass, run)` and EPA not null (includes sacks/scrambles; excludes kneels/spikes/no-plays) |
| off_epa_play / def_epa_play | mean EPA per offensive play / per opponent play (lower is better on defense) |
| off_success / def_success | share of plays with EPA > 0 |
| off_pass_epa, off_rush_epa | EPA per dropback / per designed run |
| pass_rate | dropbacks / scrimmage plays |
| neutral_pass_rate | pass rate on 1st-2nd down, win prob 0.2-0.8, > 120 s left in half |
| neutral_sec_per_play | mean clock seconds between consecutive snaps on the same drive in neutral situations (pace) |
| yards_gained / yards_allowed | net scrimmage yards (sack yardage included) |
| turnovers / takeaways | INT thrown + fumbles lost / opponent's |
| sacks_taken / sacks_made | |
| top_seconds | time of possession: sum of `drive_time_of_possession` over unique drives |
| rz_plays | scrimmage plays snapped at or inside the opponent 20 |
| venue | home / away / neutral |
| rest_days, team_spread | team perspective (positive spread = this team favored) |
| margin, outcome | points for - against; W/L/T |

### agg_team_season
Season totals and per-game (`*_pg`) by `split` (all/home/away) and `season_type`. Efficiency metrics are play-weighted.

### fact_player_game (one row per player per game; QB/RB/FB/WR/TE)
| column | definition |
|---|---|
| box score | completions, attempts, passing_yards/tds/interceptions, sacks_suffered, carries, rushing_yards/tds, targets, receptions, receiving_yards/tds, EPA columns, fantasy_points_ppr |
| offense_snaps / offense_pct | PFR snap counts mapped to GSIS via `players.pfr_id` |
| target_share | targets / team targets (nflverse value when present) |
| rush_share | carries / team carries |
| tgt_rz, car_rz, tgt_i10, car_i10, tgt_i5, car_i5 | targets / carries at or inside the 20 / 10 / 5 |
| rz_opportunities | tgt_rz + car_rz |
| yards_per_carry, catch_rate, yards_per_target, completion_pct | ratio metrics (NaN when denominator 0) |
| scrimmage_tds, anytime_td | rush + rec TDs; 1 if rush/rec/special-teams TD |
| snaps_known | 1 when the snap row matched |
| zero rows | games with offensive snaps but no box-score row are added with zero counting stats |
| **not available** | routes run (no free source) |

Rolling windows (`*_l3/_l5/_l10`) are computed on demand: display versions include the current game; model
versions (`pregame=True`) end before it.

### agg_player_season
Totals and per-game by season and season type; snap_share = mean offense_pct.

### fact_roster_week, fact_injury
Weekly roster status (ACT, RES, INA, ...) and injury report (`report_status` Out/Doubtful/Questionable,
practice participation). `play_prob_prior` is a coarse prior used only to flag uncertainty.

### fact_play
Slim pbp for dashboard seasons (for nflfastR historical win-probability charts).

### feat_game
Pregame feature matrix (see `features/game_features.py`): `d_*` home-minus-away ratings, `s_*` sums, `hfa`,
`rest_diff`, `dome`, `postseason`, `d_qb_epa`, lines.

### Predictions and odds (append-only)
| table | key columns |
|---|---|
| snap_game_predictions | game_id, model_name, predicted_at_utc, data_cutoff_utc, mu/sigma margin & total, p_home_win/p_away_win/p_tie, p_home_cover/p_spread_push, p_over/p_total_push, quantiles, pmf_margin/pmf_total (JSON), top_factors (JSON), snapshot_ids, params, input_hash |
| snap_prop_predictions | player_id, game_id, market, model, mu, pi_lo/pi_hi (80%), dist_json, p_anytime, report_status, team_changed, n_prior |
| snap_odds_game | event_id, game_id, bookmaker, market (h2h/spreads/totals), outcome, price (American), point, book_last_update_utc, fetched_at_utc |
| snap_odds_props | game_id, bookmaker, odds_market, player_name_raw, player_id, match_type, line, over_price, under_price, fetched_at_utc |
| snap_live_scores | game_id, home/away_score_live, completed, fetched_at_utc |
| snap_api_usage | endpoint, credits_last, credits_estimated, credits_remaining, snapshot_id |
| demo_odds_props | SYNTHETIC lines, `is_demo=1`, kept out of snap_* tables |

### Backtests and evaluation (rebuilt)
`bt_game_predictions`, `bt_prop_predictions` (with `eval_split`), `meta_game_eval`, `meta_game_compare`,
`meta_game_calibration`, `meta_prop_eval`, `meta_prop_calibration`, `meta_data_checks`, `meta_build_runs`.

## Market math
* implied probability: `+A -> 100/(A+100)`, `-A -> A/(A+100)`
* no-vig (proportional): `p_i / (p_over + p_under)`; overround = sum - 1
* model vs market on pushable lines: `P(over) / (1 - P(push))` vs no-vig over
* EV per unit: `p_win * (decimal - 1) - p_lose` (push returns stake)
