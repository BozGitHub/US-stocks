"""Streamlit app: US share trend, risk and probability forecasts.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from forecaster import config
from forecaster.data_sources import DataUnavailable
from forecaster.model import forecast_sentence, skill_label
from forecaster.pipeline import Analysis, analyse
from forecaster.reports import DISCLAIMER, backtest_table, summary_table, to_csv, to_excel

st.set_page_config(page_title="US stock forecaster", page_icon="📈", layout="wide")

RESULTS_DIR = config.PROJECT_ROOT / "results"
UP, DOWN, NEUTRAL, MUTED = "#2a9d6f", "#d1495b", "#4c78a8", "#8a8f98"


def pct(x, digits=1, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "n/a"
    return f"{x:+.{digits}%}" if sign else f"{x:.{digits}%}"


def fmt_price(ticker: str, v: float) -> str:
    return f"{v:,.4f}" if config.asset_class(ticker) == "fx" else f"${v:,.2f}"


LEAN_ICON = {"Bullish": "🟢", "Leaning bullish": "🟢", "Neutral": "⚪", "Leaning bearish": "🔴", "Bearish": "🔴"}


def lean_line(lean: dict, cls: str) -> str:
    parts = ", ".join(f"{k.lower()} {'+' if v > 0 else '−' if v < 0 else '0'}" for k, v in lean["votes"].items())
    what = "the base currency" if cls == "fx" else "the price"
    return (f"{LEAN_ICON.get(lean['label'], '')} **Overall lean: {lean['label']}** for {what} "
            f"(votes: {parts}). This sums the model, trend and news readings; it is not a separate, back-tested forecast.")


def news_block(news: dict, container=st) -> None:
    from forecaster.news import describe_sentiment
    container.markdown(describe_sentiment(news) if "tone_daily" in news or "base_shift" in news else news.get("summary", ""))
    tone = news.get("tone_daily")
    if isinstance(tone, pd.DataFrame) and not tone.empty:
        fig = go.Figure()
        for col, color in zip(tone.columns, (NEUTRAL, "#f2a541")):
            fig.add_trace(go.Scatter(x=tone.index, y=tone[col].rolling(3, min_periods=1).mean(), name=f"{col} news tone",
                                     line=dict(color=color, width=2)))
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Average tone (3-day)",
                          legend=dict(orientation="h", y=1.1, x=0))
        container.plotly_chart(fig, width="stretch")
    heads = news.get("headlines") or {}
    for ccy, items in heads.items():
        if items:
            container.markdown(f"**Latest {ccy} headlines**")
            for h in items[:5]:
                title = (h.get("title") or h.get("url", "")).replace("[", "(").replace("]", ")")
                container.markdown(f"- [{title}]({h['url']}) · {h.get('domain', '')}")
    container.caption("News tone from GDELT (free). It measures how positive the wording of news is, not price "
                      "direction, and has not been back-tested; a history is being saved daily so it can be tested later.")


@st.cache_data(show_spinner=False, ttl=6 * 3600)
def _cached_analysis(ticker, start, use_macro, use_fund, backtest, retrain_every, threshold, _progress=None) -> Analysis:
    return analyse(
        ticker,
        start=start,
        use_macro=use_macro,
        use_fundamentals=use_fund,
        run_backtest=backtest,
        retrain_every=retrain_every,
        threshold=threshold,
        progress=_progress,
    )


def run_analysis(*args) -> Analysis:
    bar = st.progress(0.0, text="Downloading data and running the back-test")
    try:
        return _cached_analysis(*args, _progress=lambda frac, msg: bar.progress(min(frac, 1.0), text=msg))
    finally:
        bar.empty()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

st.sidebar.title("📈 US stock forecaster")
PAGES = ["Today's results", "Analyse a share"]
st.session_state.setdefault("page", PAGES[0])
page = st.sidebar.radio("View", PAGES, key="page", label_visibility="collapsed")

with st.sidebar.expander("Settings", expanded=False):
    start_year = st.slider("History from", 2000, 2018, int(config.DEFAULT_START[:4]))
    use_macro = st.checkbox("Use economic data (FRED)", value=True)
    use_fund = st.checkbox("Use company accounts (SEC EDGAR)", value=bool(config.SEC_USER_AGENT))
    if use_fund and not config.SEC_USER_AGENT:
        st.caption("Add SEC_USER_AGENT to your .env file to enable company accounts.")
    run_bt = st.checkbox("Run walk-forward back-test", value=True, help="Needed for skill-adjusted probabilities.")
    retrain_every = st.select_slider("Refit model every (trading days)", [21, 63, 126, 252], value=config.RETRAIN_EVERY)
    threshold = st.slider("Back-test signal: hold when P(up) at least", 0.50, 0.70, config.SIGNAL_THRESHOLD, 0.01)

st.sidebar.caption(DISCLAIMER)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------

def price_chart(px: pd.DataFrame, years: int = 2, fx: bool = False) -> go.Figure:
    d = px.copy()
    d["sma50"] = d["close"].rolling(50).mean()
    d["sma200"] = d["close"].rolling(200).mean()
    delta = d["close"].diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    d["rsi"] = 100 - 100 / (1 + gain / loss)
    d = d[d.index >= d.index[-1] - pd.DateOffset(years=years)]

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.62, 0.18, 0.2], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=d.index, open=d["open"], high=d["high"], low=d["low"], close=d["close"],
                                 name="Price", increasing_line_color=UP, decreasing_line_color=DOWN), 1, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d["sma50"], name="50-day avg", line=dict(color=NEUTRAL, width=1.5)), 1, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d["sma200"], name="200-day avg", line=dict(color="#f2a541", width=1.5)), 1, 1)
    colors = np.where(d["close"] >= d["open"], UP, DOWN)
    fig.add_trace(go.Bar(x=d.index, y=d["volume"], name="Volume", marker_color=colors, opacity=0.6), 2, 1)
    fig.add_trace(go.Scatter(x=d.index, y=d["rsi"], name="RSI 14", line=dict(color=NEUTRAL, width=1.2)), 3, 1)
    for lvl in (30, 70):
        fig.add_hline(y=lvl, line=dict(color=MUTED, dash="dot", width=1), row=3, col=1)
    fig.update_layout(height=620, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.04, x=0))
    fig.update_yaxes(title_text="Rate" if fx else "Price ($)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    fig.update_yaxes(title_text="RSI", range=[0, 100], row=3, col=1)
    return fig


def range_chart(a: Analysis) -> go.Figure:
    last = float(a.prices["close"].iloc[-1])
    fig = go.Figure()
    labels = list(a.forecasts)
    for i, (label, fc) in enumerate(a.forecasts.items()):
        lo, mid, hi = (last * (1 + r) for r in (fc.q_low, fc.q_mid, fc.q_high))
        fig.add_trace(go.Scatter(x=[lo, hi], y=[label, label], mode="lines", line=dict(color=NEUTRAL, width=14),
                                 opacity=0.35, showlegend=i == 0, name="80% range",
                                 hovertemplate="%{x:,.4g}<extra></extra>"))
        fig.add_trace(go.Scatter(x=[mid], y=[label], mode="markers", marker=dict(color=NEUTRAL, size=14, symbol="diamond"),
                                 showlegend=i == 0, name="Middle estimate", hovertemplate="%{x:,.4g}<extra></extra>"))
    fig.add_vline(x=last, line=dict(color=MUTED, dash="dash"), annotation_text=f"Last close {fmt_price(a.ticker, last)}")
    fig.update_layout(height=240, margin=dict(l=10, r=10, t=40, b=10), xaxis_title="Rate" if a.asset_class == "fx" else "Price ($)",
                      yaxis=dict(categoryorder="array", categoryarray=labels[::-1]),
                      legend=dict(orientation="h", y=1.25, x=0))
    return fig


def factor_chart(contrib: pd.DataFrame, n: int = 12) -> go.Figure:
    d = contrib.head(n).iloc[::-1]
    colors = np.where(d["contribution"] >= 0, UP, DOWN)
    fig = go.Figure(go.Bar(x=d["contribution"], y=d["description"], orientation="h", marker_color=colors,
                           customdata=d["value"], hovertemplate="%{y}<br>current value %{customdata:.3g}"
                           "<br>effect %{x:+.3f}<extra></extra>"))
    fig.update_layout(height=40 + 32 * len(d), margin=dict(l=10, r=10, t=10, b=10),
                      xaxis_title="Push on the raw model (log-odds): right = more likely up")
    return fig


def calibration_chart(cal: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0.3, 0.8], y=[0.3, 0.8], mode="lines", line=dict(color=MUTED, dash="dot"), name="Perfect"))
    fig.add_trace(go.Scatter(x=cal["predicted"], y=cal["observed"], mode="markers+lines",
                             marker=dict(size=np.clip(np.sqrt(cal["days"]) * 1.2, 6, 30), color=NEUTRAL),
                             line=dict(color=NEUTRAL), name="Model", customdata=cal["days"],
                             hovertemplate="said %{x:.0%}, rose %{y:.0%} (%{customdata} days)<extra></extra>"))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), xaxis_title="Predicted probability of a rise",
                      yaxis_title="How often it actually rose", xaxis_tickformat=".0%", yaxis_tickformat=".0%")
    return fig


def equity_chart(eq: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for col, color in zip(eq.columns, (NEUTRAL, MUTED)):
        fig.add_trace(go.Scatter(x=eq.index, y=eq[col], name=col, line=dict(color=color, width=2)))
    fig.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="Growth of $1", yaxis_type="log",
                      legend=dict(orientation="h", y=1.08, x=0))
    return fig


def rolling_accuracy_chart(bt: pd.DataFrame) -> go.Figure:
    hit = ((bt["prob_up"] >= 0.5) == (bt["actual_up"] == 1)).astype(float).rolling(250).mean()
    base = bt["actual_up"].rolling(250).mean()
    always = np.maximum(base, 1 - base)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hit.index, y=hit, name="Raw model accuracy", line=dict(color=NEUTRAL)))
    fig.add_trace(go.Scatter(x=always.index, y=always, name="Always guessing the usual direction", line=dict(color=MUTED, dash="dot")))
    fig.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10), yaxis_tickformat=".0%",
                      yaxis_title="Rolling 1-year accuracy", legend=dict(orientation="h", y=1.1, x=0))
    return fig


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------

def analyse_page():
    options = ([f"{t} · {v['name']}" for t, v in config.UNIVERSE.items()]
               + [f"{t} · {v['name']}" for t, v in config.FX_PAIRS.items()] + ["Other ticker…"])
    c1, c2 = st.columns([3, 1])
    wanted = st.session_state.pop("open_ticker", None)
    index = next((i for i, o in enumerate(options) if o.split(" · ")[0] == wanted), 0)
    choice = c1.selectbox("Share or currency pair", options, index=index)
    ticker = choice.split(" · ")[0]
    if choice == "Other ticker…":
        ticker = c1.text_input("US ticker symbol (or Yahoo FX symbol such as EURJPY=X)", "").strip().upper()
    c2.write("")
    c2.write("")
    go_btn = c2.button("Analyse", type="primary", width="stretch")

    if not ticker:
        st.info("Type a US ticker symbol, for example ADBE or LLY.")
        return
    if wanted == ticker:
        go_btn = True
    if not go_btn and st.session_state.get("last_ticker") != ticker:
        st.info("Choose a share and press **Analyse**. The first run for a share takes about a minute "
                "while data downloads and the back-test runs; later runs are cached.")
        return
    st.session_state["last_ticker"] = ticker

    try:
        a = run_analysis(ticker, f"{start_year}-01-01", use_macro, use_fund, run_bt, retrain_every, threshold)
    except DataUnavailable as exc:
        st.error(str(exc))
        return
    except ValueError as exc:
        st.error(f"Could not model {ticker}: {exc}")
        return

    name = config.display_name(a.ticker) or a.fundamentals_snapshot.get("name", "")
    last = a.prices["close"].iloc[-1]
    chg = a.prices["close"].pct_change().iloc[-1]
    st.subheader(f"{a.ticker} {('· ' + name) if name else ''}")
    st.caption(f"Data up to {a.prices.index[-1]:%A %d %B %Y} · last close {fmt_price(a.ticker, last)} ({chg:+.2%} on the day) · "
               f"{len(a.features)} input features")
    for note in a.notes:
        st.warning(note)

    m = st.columns(4)
    m[0].metric("Trend", a.trend["label"], f"{pct(a.trend['ret_3m'], sign=True)} over 3 months")
    m[1].metric("Risk level", a.risk["label"], f"{pct(a.risk['volatility_60d'], 0)} annualised volatility", delta_color="off")
    for col, (label, fc) in zip(m[2:], a.forecasts.items()):
        col.metric(f"Chance of a rise · {label}", pct(fc.prob_up, 0),
                   f"{fc.prob_up - fc.base_rate:+.0%} vs usual {pct(fc.base_rate, 0)}",
                   delta_color="normal" if abs(fc.prob_up - fc.base_rate) >= 0.005 else "off")

    if a.lean:
        st.markdown(lean_line(a.lean, a.asset_class))
    for label, fc in a.forecasts.items():
        st.markdown(f"**{label}:** {forecast_sentence(fc)}")
    st.caption(DISCLAIMER)

    tab_names = ["Price chart", "Forecast range", "Key factors", "Back-test", "Risk & trend detail", "Downloads"]
    if a.asset_class == "fx":
        tab_names.insert(1, "News")
    tabs = st.tabs(tab_names)
    if a.asset_class == "fx":
        with tabs[1]:
            if a.news:
                news_block(a.news)
            else:
                st.info("News sentiment could not be loaded this time.")
        tabs = [tabs[0]] + list(tabs[2:])

    with tabs[0]:
        yrs = st.radio("Show", [1, 2, 5, 10], index=1, horizontal=True, format_func=lambda y: f"{y} yr")
        st.plotly_chart(price_chart(a.prices, yrs, fx=a.asset_class == "fx"), width="stretch")

    with tabs[1]:
        st.plotly_chart(range_chart(a), width="stretch")
        rows = []
        for label, fc in a.forecasts.items():
            rows.append({
                "Horizon": label, "Chance of a rise": pct(fc.prob_up, 0), "Raw model": pct(fc.prob_raw, 0),
                "Usual rate": pct(fc.base_rate, 0), "Evidence of skill": skill_label(fc),
                "Low (10th pct)": pct(fc.q_low, sign=True), "Middle": pct(fc.q_mid, sign=True),
                "High (90th pct)": pct(fc.q_high, sign=True),
            })
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("The range is where the model expects the return to land 8 times out of 10. "
                   "The chance of a rise is the raw model's estimate moderated by how much skill it showed in the back-test.")

    with tabs[2]:
        h = st.radio("Horizon", list(a.forecasts), horizontal=True, key="factor_h")
        fc = a.forecasts[h]
        c1, c2 = st.columns([3, 2])
        c1.markdown("**What is pushing today's forecast** (raw model, before skill adjustment)")
        c1.plotly_chart(factor_chart(fc.contributions), width="stretch")
        c2.markdown("**Most influential inputs overall**")
        imp = fc.importance.head(15)[["description", "share"]].rename(columns={"description": "Input", "share": "Share of influence"})
        c2.dataframe(imp.style.format({"Share of influence": "{:.1%}"}), hide_index=True, width="stretch")
        with st.expander("All factors with current values"):
            st.dataframe(fc.contributions, hide_index=True, width="stretch")

    with tabs[3]:
        if not run_bt:
            st.info("Back-test switched off in Settings.")
        else:
            h = st.radio("Horizon", list(a.forecasts), horizontal=True, key="bt_h")
            fc = a.forecasts[h]
            if fc.backtest.empty:
                st.info("Not enough history for a walk-forward back-test.")
            else:
                st.markdown(
                    f"Walk-forward test: the model was refitted every {retrain_every} trading days using only data "
                    f"available at the time, then scored on the following days it had never seen. "
                    f"**{skill_label(fc)}** for this share at this horizon."
                )
                k = st.columns(4)
                mt = fc.metrics
                k[0].metric("ROC AUC", f"{mt['ROC AUC (0.5 = no skill)']:.2f}", "0.50 = coin flip", delta_color="off")
                k[1].metric("Range coverage", pct(mt["Range coverage (target 80%)"], 0), "target 80%", delta_color="off")
                k[2].metric("Model long/cash a year", pct(mt["Model long/cash: annualised return"], 1),
                            f"buy & hold {pct(mt['Buy and hold: annualised return'], 1)}", delta_color="off")
                k[3].metric("Max drawdown", pct(mt["Model long/cash: max drawdown"], 0),
                            f"buy & hold {pct(mt['Buy and hold: max drawdown'], 0)}", delta_color="off")
                c1, c2 = st.columns(2)
                c1.markdown("**Calibration** (skill-adjusted probabilities)")
                c1.plotly_chart(calibration_chart(fc.calibration), width="stretch")
                c2.markdown(f"**Illustrative strategy:** hold the share for {fc.horizon} days when P(up) ≥ {threshold:.0%}, else cash")
                c2.plotly_chart(equity_chart(fc.equity), width="stretch")
                st.markdown("**Is the raw model beating a simple guess?**")
                st.plotly_chart(rolling_accuracy_chart(fc.backtest), width="stretch")
                st.dataframe(
                    pd.DataFrame([(k_, v) for k_, v in mt.items()], columns=["Metric", "Value"]).astype({"Value": str}),
                    hide_index=True, width="stretch",
                )
                st.caption("The strategy ignores taxes and most costs (0.05% per switch), uses no leverage, "
                           "and is for judging the model only, not a trading recommendation.")

    with tabs[4]:
        c1, c2 = st.columns(2)
        c1.markdown("**Trend checks**")
        for k_, v in a.trend["checks"].items():
            c1.write(("✅ " if v else "❌ ") + k_)
        c1.write(f"Return: 1 month {pct(a.trend['ret_1m'], sign=True)}, 3 months {pct(a.trend['ret_3m'], sign=True)}, "
                 f"1 year {pct(a.trend['ret_1y'], sign=True)}")
        c2.markdown("**Risk measures**")
        r = a.risk
        c2.write(f"Volatility (60 days, annualised): {pct(r['volatility_60d'])} — higher than "
                 f"{pct(r['volatility_percentile'], 0)} of its own history")
        c2.write(f"Largest fall from a peak in the last year: {pct(r['max_drawdown_1y'])}")
        c2.write(f"A bad week (worst 5% of weeks, last 3 years): {pct(r['weekly_var_95'], sign=True)}")
        if a.asset_class != "fx":
            c2.write(f"Beta to the S&P 500 (1 year): {r['beta_1y']:.2f}")
        if a.fundamentals_snapshot:
            s = a.fundamentals_snapshot
            c2.markdown("**Latest company accounts (SEC EDGAR)**")
            if "revenue_ttm" in s:
                c2.write(f"Revenue, last 12 months to {s['revenue_period_end']}: ${s['revenue_ttm'] / 1e9:,.1f}bn")
            if "net_income_ttm" in s:
                c2.write(f"Net income, last 12 months: ${s['net_income_ttm'] / 1e9:,.1f}bn")
            if "eps_ttm" in s:
                c2.write(f"Diluted EPS, last 12 months: ${s['eps_ttm']:.2f}")

    with tabs[5]:
        st.download_button("Excel report (all sheets)", to_excel(a), f"{a.ticker}_forecast_report.xlsx",
                           "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", type="primary")
        st.download_button("Summary (CSV)", to_csv(summary_table(a)), f"{a.ticker}_summary.csv", "text/csv")
        bt = backtest_table(a)
        if not bt.empty:
            st.download_button("Back-test predictions (CSV)", to_csv(bt), f"{a.ticker}_backtest.csv", "text/csv")
        st.download_button("Prices and all features (CSV)", to_csv(a.dataset.reset_index()), f"{a.ticker}_data.csv", "text/csv")


def _open_full(ticker: str) -> None:
    st.session_state["open_ticker"] = ticker
    st.session_state["page"] = "Analyse a share"


def spark_chart(points: list, fx: bool = False) -> go.Figure:
    d = pd.DataFrame(points, columns=["date", "close"])
    d["date"] = pd.to_datetime(d["date"])
    color = UP if d["close"].iloc[-1] >= d["close"].iloc[0] else DOWN
    fig = go.Figure(go.Scatter(x=d["date"], y=d["close"], mode="lines", line=dict(color=color, width=2),
                               hovertemplate="%{x|%d %b %Y}<br>%{y:,.4g}<extra></extra>"))
    fig.update_layout(height=180, margin=dict(l=10, r=10, t=10, b=10), yaxis_tickprefix="" if fx else "$", showlegend=False)
    return fig


@st.cache_data(show_spinner=False, ttl=6 * 3600)
def live_news(ticker: str) -> dict | None:
    """News for a pair when the daily run could not get it (fetched from this server instead)."""
    from forecaster import news as news_mod
    from forecaster.news import pair_sentiment
    news_mod.ATTEMPTS = 2
    try:
        return pair_sentiment(ticker)
    except Exception:
        return None


def results_page():
    path = RESULTS_DIR / "results.json"
    st.subheader("Today's results")
    if not path.exists():
        st.info("No daily results yet. They are produced by the daily GitHub job (or `python scripts/run_universe.py`). "
                "Meanwhile you can analyse any share on the **Analyse a share** page.")
        return
    meta = json.loads(path.read_text())
    res_all = meta.get("results", [])
    group = st.radio("Show", ["Shares", "Forex"], horizontal=True, label_visibility="collapsed")
    fx = group == "Forex"
    res = [r for r in res_all if (r.get("asset_class", "share") == "fx") == fx]
    if not res:
        st.info(f"No {group.lower()} in the last daily run yet. They appear after the next run.")
        return
    no_skill = sum(r["horizons"]["1 month"]["skill"] == "No reliable skill shown" for r in res)
    st.caption(f"Data up to {pd.Timestamp(meta['data_up_to']):%A %d %B %Y} · updated {meta['generated']}")
    st.markdown(
        f"For **{no_skill} of {len(res)}** {'pairs' if fx else 'shares'} the back-test found no reliable skill in the 1-month forecast, "
        "so most chances of a rise sit close to how often each has risen in the past."
    )
    used = meta.get("settings", {})
    if not used.get("fundamentals", True) or not used.get("macro", True):
        st.caption("This run did not use all data sources (see Settings in the full analysis).")

    by_ticker = {r["ticker"]: r for r in res}
    order = sorted(res, key=lambda r: r["horizons"]["1 month"]["prob_up"] - r["horizons"]["1 month"]["base_rate"], reverse=True)
    labels = [f"{r['ticker']} · {r['name']}" for r in order]
    pick = st.selectbox("Pair" if fx else "Share", labels, help="Sorted by the 1-month chance of a rise compared with the usual rate")
    r = by_ticker[pick.split(" · ")[0]]
    if fx and not (r.get("news") or {}).get("headlines"):
        with st.spinner("Fetching the latest news…"):
            fresh = live_news(r["ticker"])
        if fresh:
            from forecaster.news import overall_lean
            m = r["horizons"]["1 month"]
            r = {**r, "news": fresh, "lean": overall_lean(m["prob_up"], m["base_rate"], r["trend_score"], fresh["label"])}
    if r.get("lean"):
        st.markdown(lean_line(r["lean"], r.get("asset_class", "share")))

    c = st.columns(2)
    c[0].metric("Trend", r["trend"], f"{pct(r['ret_3m'], sign=True)} over 3 months")
    c[1].metric("Risk level", r["risk"], f"{pct(r['volatility'], 0)} volatility", delta_color="off")
    c = st.columns(2)
    for col, label in zip(c, ["1 week", "1 month"]):
        h = r["horizons"][label]
        col.metric(f"Chance of a rise · {label}", pct(h["prob_up"], 0), f"{h['prob_up'] - h['base_rate']:+.0%} vs usual {pct(h['base_rate'], 0)}",
                   delta_color="normal" if abs(h["prob_up"] - h["base_rate"]) >= 0.005 else "off")
        col.caption(f"Range {pct(h['q_low'], sign=True)} to {pct(h['q_high'], sign=True)} · {h['skill']}")
    st.plotly_chart(spark_chart(r["prices_1y"], fx), width="stretch", config={"displayModeBar": False})
    if r.get("news"):
        with st.expander(f"News: {r['news']['label']}", expanded=True):
            news_block(r["news"])
    top = r["horizons"]["1 month"]["top_factors"][:4]
    if top:
        st.markdown("**What is pushing the 1-month model:** " + "; ".join(
            f"{'▲' if f['direction'] == 'up' else '▼'} {f['factor']}" for f in top))
    st.button(f"Full analysis of {r['ticker']}", on_click=_open_full, args=(r["ticker"],), type="primary")

    st.markdown("#### All pairs" if fx else "#### All shares")
    rows = [{
        "Ticker": x["name"] if fx else x["ticker"], "Lean": (x.get("lean") or {}).get("label"),
        **({"News": (x.get("news") or {}).get("label")} if fx else {}),
        "Trend": x["trend"], "Risk": x["risk"],
        "Rise 1w": x["horizons"]["1 week"]["prob_up"], "Rise 1m": x["horizons"]["1 month"]["prob_up"],
        "Usual 1m": x["horizons"]["1 month"]["base_rate"], "1m low": x["horizons"]["1 month"]["q_low"],
        "1m high": x["horizons"]["1 month"]["q_high"], "Skill 1m": x["horizons"]["1 month"]["skill"],
    } for x in order]
    df = pd.DataFrame(rows)
    st.dataframe(
        df, hide_index=True, width="stretch",
        column_config={
            **{k: st.column_config.NumberColumn(k, format="percent") for k in ("Rise 1w", "Rise 1m", "Usual 1m", "1m low", "1m high")},
        },
    )
    summary = RESULTS_DIR / "summary.csv"
    if summary.exists():
        st.download_button("Download all results (CSV)", summary.read_bytes(), "daily_results.csv", "text/csv")
    st.caption(DISCLAIMER)


if page == "Analyse a share":
    analyse_page()
else:
    results_page()
