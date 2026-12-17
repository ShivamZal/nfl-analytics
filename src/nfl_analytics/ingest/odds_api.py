"""The Odds API v4 client (https://the-odds-api.com/liveapi/guides/v4/).

Documented endpoints used (sport key `americanfootball_nfl`):
  GET /v4/sports/{sport}/events                     free    list events (ids, teams, commence_time)
  GET /v4/sports/{sport}/odds                       markets x regions credits  game lines
  GET /v4/sports/{sport}/events/{eventId}/odds      markets x regions credits  player props
  GET /v4/sports/{sport}/scores                     1 credit (2 with daysFrom)  live/recent scores
Quota headers on every response: x-requests-remaining / x-requests-used / x-requests-last.
Bookmaker filter: every 10 bookmakers count as 1 region for billing.
Historical odds endpoints exist but require a paid plan; not used by default.

Safety rails
  * API key is read from the environment, sent only as a query param, never logged
    (URLs are redacted in logs) and never stored.
  * A local monthly credit ledger (snap_api_usage) + the provider's remaining-credit header
    gate every call; estimated cost is checked BEFORE calling.
  * Raw JSON responses are snapshotted with fetch timestamps (point-in-time odds history).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass

import pandas as pd

from nfl_analytics.config import Settings
from nfl_analytics.ingest.http import fetch_bytes
from nfl_analytics.ingest.snapshots import SnapshotStore
from nfl_analytics.utils.log import get_logger
from nfl_analytics.utils.timeutils import to_iso, utcnow

log = get_logger(__name__)
BASE = "https://api.the-odds-api.com/v4"
SPORT = "americanfootball_nfl"
GAME_MARKETS = ("h2h", "spreads", "totals")
PROP_MARKETS = ("player_pass_yds", "player_pass_tds", "player_pass_interceptions", "player_rush_yds",
                "player_reception_yds", "player_receptions", "player_anytime_td")


class BudgetExceeded(RuntimeError):
    pass


class OddsUnavailable(RuntimeError):
    pass


@dataclass
class CallResult:
    data: object
    fetched_at_utc: str
    credits_last: int | None
    credits_remaining: int | None
    snapshot_id: str


def estimate_cost(n_markets: int, n_bookmakers: int | None, n_regions: int = 1) -> int:
    regions = math.ceil(n_bookmakers / 10) if n_bookmakers else n_regions
    return n_markets * regions


class OddsApiClient:
    def __init__(self, settings: Settings, store: SnapshotStore | None = None, used_this_month: int = 0):
        if not settings.odds_api_key:
            raise OddsUnavailable("ODDS_API_KEY is not set - sportsbook odds are unavailable")
        self.s = settings
        self.store = store or SnapshotStore(settings.raw_dir)
        self.used_this_month = used_this_month
        self.remaining: int | None = None
        self.calls: list[dict] = []

    # ------------------------------------------------------------------ core
    def _get(self, path: str, params: dict, est_cost: int, dataset: str, partition: str) -> CallResult:
        if self.used_this_month + est_cost > self.s.odds_monthly_credit_budget:
            raise BudgetExceeded(f"call would use ~{est_cost} credits; local budget "
                                 f"{self.used_this_month}/{self.s.odds_monthly_credit_budget} used")
        if self.remaining is not None and est_cost > self.remaining:
            raise BudgetExceeded(f"provider reports only {self.remaining} credits remaining")
        url = f"{BASE}{path}"
        q = {**params, "apiKey": self.s.odds_api_key}
        fetched_at = utcnow()
        content, headers = fetch_bytes(url, params=q, timeout=30, retries=2)
        last = _int(headers.get("x-requests-last"))
        self.remaining = _int(headers.get("x-requests-remaining"))
        self.used_this_month += last if last is not None else est_cost
        rec = self.store.save(source="the_odds_api", dataset=dataset, partition=partition, url=url,
                              content=content, ext="json", fetched_at=fetched_at,
                              extra={"params": {k: v for k, v in params.items()}, "credits_last": last,
                                     "credits_remaining": self.remaining})
        self.calls.append({"called_at_utc": to_iso(fetched_at), "endpoint": path, "credits_last": last,
                           "credits_estimated": est_cost, "credits_remaining": self.remaining,
                           "snapshot_id": rec.snapshot_id})
        return CallResult(json.loads(content), to_iso(fetched_at), last, self.remaining, rec.snapshot_id)

    # ------------------------------------------------------------- endpoints
    def events(self) -> CallResult:
        return self._get(f"/sports/{SPORT}/events", {"dateFormat": "iso"}, 0, "events", "all")

    def game_odds(self, markets=GAME_MARKETS) -> CallResult:
        params = {"regions": "us", "markets": ",".join(markets), "oddsFormat": "american", "dateFormat": "iso"}
        books = self.s.odds_bookmakers
        if books:
            params.pop("regions")
            params["bookmakers"] = ",".join(books)
        return self._get(f"/sports/{SPORT}/odds", params, estimate_cost(len(markets), len(books)),
                         "game_odds", "all")

    def event_props(self, event_id: str, markets=PROP_MARKETS) -> CallResult:
        params = {"markets": ",".join(markets), "oddsFormat": "american", "dateFormat": "iso",
                  "bookmakers": ",".join(self.s.odds_bookmakers)}
        return self._get(f"/sports/{SPORT}/events/{event_id}/odds", params,
                         estimate_cost(len(markets), len(self.s.odds_bookmakers)), "event_props", event_id)

    def scores(self, days_from: int | None = 1) -> CallResult:
        params = {"dateFormat": "iso"}
        if days_from:
            params["daysFrom"] = int(days_from)
        return self._get(f"/sports/{SPORT}/scores", params, 2 if days_from else 1, "scores", "all")


def _int(v) -> int | None:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


# --------------------------------------------------------------------- normalization
def map_events_to_games(events: list[dict], dim_game: pd.DataFrame, dim_team: pd.DataFrame) -> pd.DataFrame:
    """Match provider events to nflverse game_ids by team names + kickoff within 36h."""
    name_to_abbr = dict(zip(dim_team["team_name"], dim_team["team"]))
    rows = []
    for ev in events:
        home, away = name_to_abbr.get(ev.get("home_team")), name_to_abbr.get(ev.get("away_team"))
        ct = pd.Timestamp(ev["commence_time"])
        cand = dim_game[(dim_game["home_team"] == home) & (dim_game["away_team"] == away)]
        cand = cand[(cand["kickoff_utc"] - ct).abs() <= pd.Timedelta(hours=36)]
        rows.append({"event_id": ev["id"], "provider_home": ev.get("home_team"), "provider_away": ev.get("away_team"),
                     "commence_time_utc": to_iso(ct.to_pydatetime()),
                     "game_id": cand["game_id"].iat[0] if len(cand) == 1 else None})
    return pd.DataFrame(rows)


def normalize_game_odds(payload: list[dict], fetched_at_utc: str, event_map: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ev in payload:
        for bm in ev.get("bookmakers", []):
            for mkt in bm.get("markets", []):
                for oc in mkt.get("outcomes", []):
                    rows.append({"event_id": ev["id"], "bookmaker": bm["key"], "bookmaker_title": bm.get("title"),
                                 "market": mkt["key"], "outcome": oc["name"], "price": oc.get("price"),
                                 "point": oc.get("point"), "book_last_update_utc": mkt.get("last_update"),
                                 "home_team_name": ev.get("home_team"), "away_team_name": ev.get("away_team"),
                                 "fetched_at_utc": fetched_at_utc, "source": "the_odds_api", "is_demo": 0})
    df = pd.DataFrame(rows)
    return df.merge(event_map[["event_id", "game_id"]], on="event_id", how="left") if not df.empty else df


def normalize_props(payload: dict, fetched_at_utc: str, game_id: str | None) -> pd.DataFrame:
    """Event-odds payload -> one row per (bookmaker, market, player, line) with over & under prices."""
    rows = []
    for bm in payload.get("bookmakers", []):
        for mkt in bm.get("markets", []):
            sides: dict[tuple, dict] = {}
            for oc in mkt.get("outcomes", []):
                player = oc.get("description")
                key = (player, oc.get("point"))
                side = sides.setdefault(key, {})
                name = (oc.get("name") or "").lower()
                side["over" if name in ("over", "yes") else "under" if name in ("under", "no") else name] = oc.get("price")
            for (player, point), prices in sides.items():
                rows.append({"event_id": payload.get("id"), "game_id": game_id, "bookmaker": bm["key"],
                             "odds_market": mkt["key"], "player_name_raw": player,
                             "line": point if point is not None else 0.5,
                             "over_price": prices.get("over"), "under_price": prices.get("under"),
                             "book_last_update_utc": mkt.get("last_update"), "fetched_at_utc": fetched_at_utc,
                             "source": "the_odds_api", "is_demo": 0})
    return pd.DataFrame(rows)


def normalize_scores(payload: list[dict], fetched_at_utc: str, event_map: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ev in payload:
        scores = {s["name"]: s.get("score") for s in (ev.get("scores") or [])}
        rows.append({"event_id": ev["id"], "completed": int(bool(ev.get("completed"))),
                     "home_score_live": _int(scores.get(ev.get("home_team"))),
                     "away_score_live": _int(scores.get(ev.get("away_team"))),
                     "provider_last_update_utc": ev.get("last_update"), "fetched_at_utc": fetched_at_utc})
    df = pd.DataFrame(rows)
    return df.merge(event_map[["event_id", "game_id"]], on="event_id", how="left") if not df.empty else df
