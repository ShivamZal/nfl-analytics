"""NFL Analytics dashboard entry point.

    streamlit run dashboard/app.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="NFL Analytics", page_icon="🏈", layout="wide")

from dashboard.lib import data as D  # noqa: E402
from dashboard.lib import ui  # noqa: E402
from dashboard.lib.bootstrap import ensure_warehouse  # noqa: E402

ensure_warehouse(D.db_path())  # hosted deploys: unpack deploy/nfl.sqlite.gz if there is no local build

pages = [
    st.Page("views/weekly.py", title="Weekly overview", icon=":material/calendar_month:", default=True),
    st.Page("views/game_detail.py", title="Game detail", icon=":material/sports_football:"),
    st.Page("views/player_explorer.py", title="Player explorer", icon=":material/person_search:"),
    st.Page("views/props.py", title="Player props", icon=":material/percent:"),
    st.Page("views/team_stats.py", title="Team stats", icon=":material/groups:"),
    st.Page("views/model_performance.py", title="Model performance", icon=":material/monitoring:"),
    st.Page("views/data_status.py", title="Data status", icon=":material/database:"),
]
nav = st.navigation(pages)
ui.sidebar_common()
ui.require_warehouse()
ui.auto_refresh_watcher()
nav.run()
