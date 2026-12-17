"""A minimal stand-in for `streamlit` + `plotly` used to smoke-execute dashboard pages headlessly.

It runs every line of page code (queries, pandas transforms, chart builders, widget logic) without a
browser. Widgets return their defaults, or a value preset in `session_state[key]`. It cannot catch
visual/layout problems or Streamlit API changes - run `streamlit run dashboard/app.py` for that.
"""
from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock

import pandas as pd


class StopPage(Exception):
    pass


class _SessionState(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k, v):
        self[k] = v


CALLS: list[tuple] = []


def _noop(name):
    def f(*a, **k):
        CALLS.append((name, a[:1]))
        return None
    return f


def _pick(key, options, fallback):
    ss = st.session_state
    if key is not None and key in ss and ss[key] in list(options):
        return ss[key]
    return fallback


class _Container:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def __getattr__(self, name):
        return getattr(st, name)


def columns(spec, **k):
    n = spec if isinstance(spec, int) else len(spec)
    return [_Container() for _ in range(n)]


def tabs(labels):
    return [_Container() for _ in labels]


def container(**k):
    return _Container()


def expander(*a, **k):
    return _Container()


def selectbox(label, options, index=0, format_func=str, key=None, **k):
    options = list(options)
    for o in options[:50]:
        format_func(o)
    if not options:
        return None
    return _pick(key, options, options[index if index is not None else 0])


def multiselect(label, options, default=None, format_func=str, key=None, **k):
    options = list(options)
    for o in options[:50]:
        format_func(o)
    if key is not None and key in st.session_state:
        return st.session_state[key]
    return list(default) if default is not None else []


def radio(label, options, index=0, format_func=str, key=None, horizontal=False, **k):
    options = list(options)
    for o in options:
        format_func(o)
    return _pick(key, options, options[index]) if options else None


def slider(label, min_value=None, max_value=None, value=None, step=None, key=None, **k):
    return st.session_state.get(key, value)


def number_input(label, value=0.0, step=None, key=None, **k):
    return st.session_state.get(key, value)


def text_input(label, value="", key=None, **k):
    return st.session_state.get(key, value)


def button(*a, **k):
    return False


def checkbox(label, value=False, key=None, **k):
    return st.session_state.get(key, value)


toggle = checkbox


def dataframe(data=None, width=None, use_container_width=None, hide_index=None, column_config=None, **k):
    assert isinstance(data, (pd.DataFrame, pd.Series)), f"st.dataframe got {type(data)}"
    if column_config:
        assert isinstance(column_config, dict)
    CALLS.append(("dataframe", (data.shape,)))


def plotly_chart(fig, width=None, use_container_width=None, key=None, **k):
    assert fig is not None, "plotly_chart received None"
    CALLS.append(("plotly_chart", (key,)))


def metric(label, value=None, delta=None, help=None, **k):
    CALLS.append(("metric", (label, value)))


def stop():
    raise StopPage()


def cache_data(func=None, **k):
    if callable(func):
        return func
    return lambda f: f


def fragment(func=None, **k):
    if callable(func):
        return func
    return lambda f: f


class _Page:
    def __init__(self, page, title=None, icon=None, default=False, **k):
        self.page, self.title = page, title


class _Nav:
    def __init__(self, pages):
        self.pages = pages

    def run(self):
        return None


def navigation(pages, **k):
    return _Nav(pages)


class _ColumnConfig:
    def __getattr__(self, name):
        return lambda *a, **k: {"type": name, **k}


st = types.ModuleType("streamlit")
for _name in ("set_page_config", "title", "header", "subheader", "markdown", "caption", "write", "info", "warning",
              "error", "success", "progress", "image", "divider", "switch_page", "rerun", "page_link", "json", "code"):
    setattr(st, _name, _noop(_name))
for _fn in (columns, tabs, container, expander, selectbox, multiselect, radio, slider, number_input, text_input, button,
            checkbox, toggle, dataframe, plotly_chart, metric, stop, cache_data, fragment, navigation):
    setattr(st, _fn.__name__ if _fn is not toggle else "toggle", _fn)
st.Page = _Page
st.column_config = _ColumnConfig()
st.session_state = _SessionState()
st.query_params = {}
st.sidebar = _Container()
st.StopPage = StopPage


def install():
    sys.modules["streamlit"] = st
    plotly = MagicMock(name="plotly")
    sys.modules["plotly"] = plotly
    sys.modules["plotly.graph_objects"] = plotly.graph_objects
    sys.modules["plotly.express"] = plotly.express
    return st
