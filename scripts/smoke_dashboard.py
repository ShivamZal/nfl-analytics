"""Headless smoke run of every dashboard page against the real warehouse, using the streamlit stub.

    python scripts/smoke_dashboard.py
Exit code 0 = every scenario executed without an exception.
"""
from __future__ import annotations

import runpy
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "tests" / "stubs")]

import streamlit_stub  # noqa: E402

st = streamlit_stub.install()

SCENARIOS = [
    ("app.py", {}),
    ("views/weekly.py", {}),
    ("views/weekly.py", {"wk_season": 2025, "wk_week": "Week 10", "wk_model": "ridge_market"}),
    ("views/weekly.py", {"wk_season": 2025, "wk_week": "Super Bowl"}),
    ("views/weekly.py", {"wk_season": 2024, "wk_week": "Week 1"}),
    ("views/game_detail.py", {"game_id": "2026_01_NE_SEA"}),
    ("views/game_detail.py", {"game_id": "2026_01_BUF_HOU"}),
    ("views/game_detail.py", {"game_id": "2025_22_SEA_NE"}),
    ("views/game_detail.py", {"game_id": "2024_01_BAL_KC"}),
    ("views/player_explorer.py", {}),
    ("views/player_explorer.py", {"pe_pos": ["QB"]}),
    ("views/props.py", {}),
    ("views/props.py", {"pp_source": "Model only (enter your own line)"}),
    ("views/props.py", {"pp_mkt": ["anytime_td"]}),
    ("views/team_stats.py", {}),
    ("views/team_stats.py", {"ts_type": "POST", "ts_split": "home", "ts_team": "SEA"}),
    ("views/model_performance.py", {}),
    ("views/model_performance.py", {"prop_split": "validation"}),
    ("views/data_status.py", {}),
]


def main() -> int:
    failures = 0
    for page, state in SCENARIOS:
        st.session_state.clear()
        st.session_state.update(state)
        streamlit_stub.CALLS.clear()
        try:
            runpy.run_path(str(ROOT / "dashboard" / page), run_name="__main__")
            outcome = "ok"
        except streamlit_stub.StopPage:
            outcome = "ok (st.stop)"
        except Exception:
            failures += 1
            outcome = "FAILED"
            traceback.print_exc()
        n_df = sum(1 for c in streamlit_stub.CALLS if c[0] == "dataframe")
        n_ch = sum(1 for c in streamlit_stub.CALLS if c[0] == "plotly_chart")
        print(f"{outcome:14s} {page:32s} {state}  tables={n_df} charts={n_ch}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
