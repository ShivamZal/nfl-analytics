"""SYNTHETIC prop lines for demo mode (NFL_DEMO_ODDS=1). NOT real sportsbook data.

Lines are the player's median over the previous 5 games rounded to x.5, priced -110/-110,
bookmaker 'DEMO'. Every row carries is_demo=1 and the dashboard watermarks it. Lines are
derived from recent results (not from our model) so the model-vs-"market" gap is not
trivially zero - but it is also meaningless for betting.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from nfl_analytics.models.odds_math import decimal_to_american
from nfl_analytics.models.prop_model import MARKETS
from nfl_analytics.utils.timeutils import to_iso, utcnow


def demo_prop_lines(candidates: pd.DataFrame, fact_player_game: pd.DataFrame) -> pd.DataFrame:
    """candidates: prop predictions table (player_id, game_id, market)."""
    if candidates.empty:
        return pd.DataFrame()
    now = to_iso(utcnow())
    last = fact_player_game.sort_values("kickoff_utc").groupby("player_id").tail(5)
    rows = []
    for (pid, market), grp in candidates.groupby(["player_id", "market"]):
        mk = MARKETS[market]
        hist = last.loc[last["player_id"] == pid, mk.stat]
        if len(hist) < 3:
            continue
        if market == "anytime_td":
            # smoothed recent TD rate + ~5% synthetic margin, over ("Yes") side only
            p = (float((hist >= 1).sum()) + 1) / (len(hist) + 4)
            line, over, under = 0.5, decimal_to_american(1 / min(p * 1.05, 0.95)), None
        else:
            line = float(np.floor(hist.median()) + 0.5)
            over, under = -110, -110
        for gid in grp["game_id"].unique():
            rows.append({"event_id": None, "game_id": gid, "bookmaker": "DEMO", "odds_market": mk.odds_api_key,
                         "market": market, "player_id": pid, "player_name_raw": grp["player_name"].iat[0],
                         "line": line, "over_price": over, "under_price": under,
                         "book_last_update_utc": now, "fetched_at_utc": now, "source": "demo", "is_demo": 1})
    return pd.DataFrame(rows)
