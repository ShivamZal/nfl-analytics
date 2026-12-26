# Model evaluation report

Numbers below come from `docs/model_evaluation_results.md`, generated from the warehouse by
`python -m nfl_analytics.pipelines.report` (build of 2026-09-11, before 2026 Week 1 Sunday). Re-run it after any build.

## Protocol

| Item | Default configuration |
|---|---|
| Data | nflverse pbp, player/team stats, snaps, schedules for 2024-2026 |
| Validation | 2024 season, weeks 6-22 (193 games) - hyperparameters and prop model selection |
| Test | 2025 season, all 285 games incl. playoffs - reported, never used for choices |
| Scheme | walk-forward: each week predicted by models refit on all games that kicked off before that week |
| Leakage controls | pregame-only ratings (strictly earlier kickoffs), constant priors when no history exists, key-number weights from seasons before the evaluated season, tests that perturb future rows |
| Uncertainty | 90% CIs for model differences via paired bootstrap resampling whole weeks |

## Game models

Test season 2025 (lower is better; coin flip = 0.693 log loss / 0.25 Brier):

| model | log loss | Brier | accuracy | calib. error | RMSE margin | RMSE total | 80% margin interval coverage |
|---|---|---|---|---|---|---|---|
| market line (nflverse) | **0.6085** | **0.2114** | 65.9% | 0.025 | 12.24 | 13.24 | 82% |
| ridge + market features | 0.6166 | 0.2154 | 64.1% | 0.056 | 12.50 | 13.33 | 81% |
| point-differential baseline | 0.6291 | 0.2203 | 63.7% | 0.064 | 12.97 | 13.65 | 81% |
| EPA ridge (football only) | 0.6349 | 0.2230 | 60.9% | 0.061 | 12.97 | 13.61 | 81% |
| gradient boosting | 0.6631 | 0.2358 | 59.5% | 0.072 | 13.33 | 14.39 | 84% |
| home field only | 0.6930 | 0.2499 | 53.5% | 0.023 | 14.14 | 13.84 | 78% |

Paired differences (A - B log loss, 90% CI):

| comparison | diff | 90% CI | reading |
|---|---|---|---|
| EPA ridge vs home field | -0.058 | [-0.085, -0.031] | real signal over the naive baseline |
| EPA ridge vs point differential | +0.006 | [-0.007, +0.019] | indistinguishable |
| EPA ridge vs market | +0.026 | [+0.009, +0.044] | market is better |
| ridge + market vs market | +0.008 | [-0.005, +0.023] | no evidence of improvement over the line |
| GBM vs EPA ridge | +0.028 | [+0.011, +0.046] | GBM overfits with this little data |

Takeaways
* The models learn real football signal and produce calibrated-enough probabilities (80% intervals cover ~81%).
* **Nothing beats the market line** on this sample. Spread-cover log loss for the football model is 0.710 and for
  over/under 0.715, both worse than a coin flip (0.693): there is no evidence of a betting edge on sides or totals.
* The tuned ridge penalty sat at the top of the grid (alpha = 50), another sign the feature signal is weak relative to
  noise with two seasons.
* Key-number weights (raked on 2002-2023 games) reproduce the out-of-sample margin distribution well: predicted vs
  observed share of |margin| = 3 in 2024-25 was 15.1% vs 14.9%.

## Player props

Test season 2025, selected model = shrunk EW form x opponent factor (`ewma_opp`, chosen on validation for all markets):

| market | n | MAE model | MAE season avg | MAE last 5 | 80% PI coverage | log loss model | log loss L10 hit rate |
|---|---|---|---|---|---|---|---|
| passing yards | 591 | **68.9** | 70.1 | 73.1 | 80% | **0.652** | 0.670 |
| passing TDs | 591 | **0.98** | 0.99 | 1.00 | 94%* | **0.614** | 0.633 |
| interceptions | 591 | **0.67** | 0.67 | 0.70 | 94%* | **0.572** | 0.590 |
| rushing yards | 1244 | **23.1** | 23.7 | 24.2 | 80% | **0.673** | 0.684 |
| receiving yards | 2812 | **22.0** | 23.2 | 23.2 | 85% | **0.651** | 0.664 |
| receptions | 2812 | **1.60** | 1.68 | 1.68 | 89%* | **0.618** | 0.635 |
| anytime TD | 3874 | 0.41 | 0.41 | 0.41 | - | 0.544 (calib. err 0.039) | - |

\* discrete intervals over-cover because quantile endpoints are inclusive.

Takeaways
* Projections beat season-average and last-5 baselines in every yardage/count market, and **model probabilities
  beat descriptive hit rates** at every tested threshold - evidence that "he went over in 7 of his last 10" is a weak
  forecast on its own.
* Probability tests use *pseudo-lines* (prior-5-game median + 0.5) because free historical prop lines do not exist.
  This validates calibration, not profitability.

## How much does two seasons of history hurt? (extended-history experiment)

`make build-extended` trains with 2018+ history (validation 2023, test 2024-2025). Dashboard coverage is unchanged.

Like-for-like on the same 284 non-tie 2025 test games:

| model | log loss, 2 seasons | log loss, 2018+ | change |
|---|---|---|---|
| market line | 0.6085 | 0.6089 | 0.000 (benchmark; only sigma estimate changes) |
| ridge + market | 0.6166 | 0.6123 | -0.004 |
| EPA ridge | 0.6349 | 0.6322 | -0.003 |
| gradient boosting | 0.6631 | 0.6416 | **-0.021** |
| home field | 0.6930 | 0.6911 | -0.002 |

On the larger 570-game 2024-25 test, ridge + market matched the market (0.6018 vs 0.6021, diff CI [-0.005, +0.005]),
and the tuned ridge penalty dropped from 50 to 1 - the model can use more of its features once it has more data.
For props, extra history flipped validation model selection to gradient boosting for 6 of 7 markets, and GBM beat the
simpler projection on the 2024-25 test (e.g. passing yards MAE 67.8 vs 73.1, receiving yards 21.9 vs 22.2).

**Recommendation:** keep the three-season dashboard, but set `NFL_HISTORY_START_SEASON=2018` for training once you are
comfortable with the longer full build (~25 min vs ~5 min on a 2-core machine; in-season `make refresh` skips the
backtest and stays fast). The gain is modest for the linear game model and meaningful for flexible models and props.

## What would change these conclusions
* Timestamped historical prices (The Odds API paid historical endpoints) to test *opening* or *Tuesday* lines, where
  public-stat models have a better chance than against near-closing numbers.
* Injury/depth-chart-aware usage projections and weather forecasts.
* A forward test: the pipeline already stores every pregame forecast and odds snapshot with timestamps, so each week
  of 2026 adds a genuinely out-of-sample, point-in-time evaluation (Model performance -> Live forecast tracking).
