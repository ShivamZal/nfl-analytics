from __future__ import annotations

import time

import requests

from nfl_analytics.utils.log import get_logger

log = get_logger(__name__)
USER_AGENT = "nfl-analytics/0.1 (+personal research project)"


class FetchError(RuntimeError):
    pass


def fetch_bytes(url: str, *, params: dict | None = None, timeout: int = 120, retries: int = 3,
                backoff: float = 2.0) -> tuple[bytes, requests.structures.CaseInsensitiveDict]:
    """GET with retries + exponential backoff. Returns (content, headers).

    4xx responses other than 429 are not retried (they will not fix themselves).
    """
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            resp = requests.get(url, params=params, timeout=timeout, headers={"User-Agent": USER_AGENT})
            if resp.status_code == 200:
                return resp.content, resp.headers
            if resp.status_code != 429 and 400 <= resp.status_code < 500:
                raise FetchError(f"HTTP {resp.status_code} for {_redact(url)}: {resp.text[:200]}")
            last_exc = FetchError(f"HTTP {resp.status_code} for {_redact(url)}")
        except FetchError:
            raise
        except requests.RequestException as exc:  # network errors
            last_exc = exc
        if attempt < retries:
            sleep = backoff ** attempt
            log.warning("fetch failed (%s), retry %d/%d in %.0fs", last_exc, attempt, retries, sleep)
            time.sleep(sleep)
    raise FetchError(f"giving up on {_redact(url)}: {last_exc}")


def _redact(url: str) -> str:
    """Strip query strings (may contain apiKey) before logging."""
    return url.split("?")[0]
