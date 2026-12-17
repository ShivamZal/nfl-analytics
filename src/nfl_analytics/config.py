"""Central configuration.

All settings come from environment variables (optionally loaded from a local
``.env``). Secrets such as ``ODDS_API_KEY`` are never logged or written to the
warehouse; ``Settings.__repr__`` masks them.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

try:  # python-dotenv is optional at import time
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def infer_nfl_season(now: datetime | None = None) -> int:
    """NFL season label for a date. Jan-Feb games belong to the previous season.

    March-August is the off-season; we treat the upcoming season as current
    because schedules for it are already published by then.
    """
    now = now or datetime.now(timezone.utc)
    return now.year if now.month >= 3 else now.year - 1


def _opt_int(name: str) -> int | None:
    raw = os.getenv(name, "").strip()
    return int(raw) if raw else None


@dataclass(frozen=True)
class Settings:
    data_dir: Path
    current_season: int
    history_start_season: int
    display_tz: str = "America/New_York"
    odds_api_key: str | None = field(default=None, repr=False)
    odds_bookmakers: tuple[str, ...] = ("draftkings", "fanduel", "betmgm", "caesars")
    odds_monthly_credit_budget: int = 500
    odds_min_refresh_minutes: int = 60
    demo_odds: bool = False

    # --- derived ---------------------------------------------------------
    @property
    def dashboard_seasons(self) -> tuple[int, int, int]:
        """Two most recent completed seasons + the current season."""
        c = self.current_season
        return (c - 2, c - 1, c)

    @property
    def model_seasons(self) -> list[int]:
        start = min(self.history_start_season, self.dashboard_seasons[0])
        return list(range(start, self.current_season + 1))

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def warehouse_path(self) -> Path:
        return self.data_dir / "warehouse" / "nfl.sqlite"

    @property
    def reports_dir(self) -> Path:
        return self.data_dir / "reports"

    @property
    def odds_enabled(self) -> bool:
        return bool(self.odds_api_key)

    def __repr__(self) -> str:  # never leak the key
        key = "set" if self.odds_api_key else "not set"
        return (
            f"Settings(data_dir={self.data_dir}, current_season={self.current_season}, "
            f"dashboard_seasons={self.dashboard_seasons}, history_start={self.history_start_season}, "
            f"odds_api_key={key}, demo_odds={self.demo_odds})"
        )


def get_settings(**overrides) -> Settings:
    current = _opt_int("NFL_CURRENT_SEASON") or infer_nfl_season()
    history = _opt_int("NFL_HISTORY_START_SEASON") or (current - 2)
    data_dir = Path(os.getenv("NFL_DATA_DIR", str(PROJECT_ROOT / "data"))).expanduser()
    if not data_dir.is_absolute():
        data_dir = (PROJECT_ROOT / data_dir).resolve()
    books = tuple(b.strip() for b in os.getenv("ODDS_BOOKMAKERS", "").split(",") if b.strip())
    values = dict(
        data_dir=data_dir,
        current_season=current,
        history_start_season=history,
        display_tz=os.getenv("NFL_DISPLAY_TZ", "America/New_York"),
        odds_api_key=(os.getenv("ODDS_API_KEY") or "").strip() or None,
        odds_bookmakers=books or ("draftkings", "fanduel", "betmgm", "caesars"),
        odds_monthly_credit_budget=_opt_int("ODDS_MONTHLY_CREDIT_BUDGET") or 500,
        odds_min_refresh_minutes=_opt_int("ODDS_MIN_REFRESH_MINUTES") or 60,
        demo_odds=os.getenv("NFL_DEMO_ODDS", "0").strip() in {"1", "true", "yes"},
    )
    values.update(overrides)
    return Settings(**values)
