"""Offline tests: synthetic prices, a synthetic SEC payload and the no-look-ahead rules."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from forecaster import fundamentals as fu
from forecaster.features import build_dataset, macro_features
from forecaster.model import current_forecast, evaluate_backtest, shrink_weight, walk_forward


def synthetic_prices(n: int = 1600, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.015, n)))
    high = close * (1 + rng.uniform(0, 0.01, n))
    low = close * (1 - rng.uniform(0, 0.01, n))
    return pd.DataFrame(
        {"open": close * (1 + rng.normal(0, 0.003, n)), "high": high, "low": low, "close": close,
         "volume": rng.integers(1_000_000, 5_000_000, n).astype(float)},
        index=idx,
    )


def synthetic_market(index: pd.DatetimeIndex) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    n = len(index)
    return pd.DataFrame(
        {"spx": 3000 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n))), "vix": 18 + rng.normal(0, 2, n),
         "tnx": 2.5 + np.cumsum(rng.normal(0, 0.02, n)), "irx": 1.5 + np.cumsum(rng.normal(0, 0.01, n))},
        index=index,
    )


def test_features_do_not_use_future_prices():
    px = synthetic_prices()
    market = synthetic_market(px.index)
    data, feats = build_dataset(px, market)
    cut = px.index[1200]
    data_cut, _ = build_dataset(px[px.index <= cut], market[market.index <= cut])
    common = data_cut.index[data_cut.index <= cut]
    pd.testing.assert_frame_equal(data.loc[common, feats], data_cut.loc[common, feats], check_freq=False)


def test_targets_look_forward():
    px = synthetic_prices()
    data, _ = build_dataset(px)
    t = data.index[100]
    pos = px.index.get_loc(t)
    assert data.loc[t, "fwd_ret_5d"] == pytest.approx(px["close"].iloc[pos + 5] / px["close"].iloc[pos] - 1)
    assert data["fwd_ret_5d"].iloc[-5:].isna().all()


def test_macro_is_lagged_to_publication():
    dates = pd.bdate_range("2020-01-01", "2020-06-30")
    cpi = pd.Series([100, 101, 102, 103, 104, 105], index=pd.date_range("2020-01-01", periods=6, freq="MS"))
    unrate = pd.Series([3.5, 3.6, 4.4, 14.7, 13.2, 11.0], index=cpi.index)
    out = macro_features({"UNRATE": unrate}, dates)
    # April's 14.7% (dated 1 April) must not appear until about 36 days later.
    assert out.loc["2020-04-15", "UNRATE"] == 4.4
    assert out.loc["2020-05-15", "UNRATE"] == 14.7


def test_walk_forward_backtest_runs_and_reports():
    px = synthetic_prices()
    data, feats = build_dataset(px, synthetic_market(px.index))
    bt = walk_forward(data, feats, 5, min_train=600, retrain_every=126)
    assert not bt.empty and bt.index.min() >= data.index[600]
    assert {"prob_up", "prob_adj", "q_low", "q_high", "actual_ret"} <= set(bt.columns)
    metrics, equity, cal = evaluate_backtest(bt, 5)
    assert 0 <= metrics["Range coverage (target 80%)"] <= 1
    assert not equity.empty and not cal.empty
    fc = current_forecast(data, feats, "1 week", 5)
    assert 0 < fc.prob_up < 1 and fc.q_low <= fc.q_mid <= fc.q_high


def test_shrink_weight_ignores_noise_and_keeps_signal():
    rng = np.random.default_rng(3)
    n = 2000
    base = pd.Series(0.55, index=range(n))
    noise = pd.Series(rng.uniform(0.3, 0.8, n))
    y = pd.Series((rng.uniform(size=n) < 0.55).astype(float))
    assert shrink_weight(noise, base, y) < 0.15
    true_p = pd.Series(rng.uniform(0.3, 0.8, n))
    y2 = pd.Series((rng.uniform(size=n) < true_p).astype(float))
    assert shrink_weight(true_p, base, y2) > 0.8


def _fact(start, end, val, filed, form="10-Q"):
    d = {"end": end, "val": val, "filed": filed, "form": form}
    if start:
        d["start"] = start
    return d


def synthetic_facts() -> dict:
    rev = [
        _fact("2021-01-01", "2021-03-31", 100, "2021-05-01"),
        _fact("2021-04-01", "2021-06-30", 110, "2021-08-01"),
        _fact("2021-07-01", "2021-09-30", 120, "2021-11-01"),
        _fact("2021-01-01", "2021-12-31", 460, "2022-02-15", "10-K"),
        _fact("2022-01-01", "2022-03-31", 130, "2022-05-01"),
        # A later restatement of Q1 2021 must be ignored in favour of the first-reported value.
        _fact("2021-01-01", "2021-03-31", 90, "2022-05-01"),
    ]
    ni = [
        _fact("2021-01-01", "2021-03-31", 10, "2021-05-01"),
        _fact("2021-04-01", "2021-06-30", 11, "2021-08-01"),
        _fact("2021-07-01", "2021-09-30", 12, "2021-11-01"),
        _fact("2021-01-01", "2021-12-31", 46, "2022-02-15", "10-K"),
        _fact("2022-01-01", "2022-03-31", 13, "2022-05-01"),
    ]
    eps = [
        _fact("2021-01-01", "2021-03-31", 1.0, "2021-05-01"),
        _fact("2021-04-01", "2021-06-30", 1.1, "2021-08-01"),
        _fact("2021-07-01", "2021-09-30", 1.2, "2021-11-01"),
        _fact("2021-01-01", "2021-12-31", 4.6, "2022-02-15", "10-K"),
        _fact("2022-01-01", "2022-03-31", 1.3, "2022-05-01"),
    ]
    eq = [_fact(None, "2021-12-31", 500, "2022-02-15", "10-K"), _fact(None, "2022-03-31", 520, "2022-05-01")]
    li = [_fact(None, "2021-12-31", 1000, "2022-02-15", "10-K"), _fact(None, "2022-03-31", 1040, "2022-05-01")]
    return {
        "entityName": "Test Co",
        "facts": {"us-gaap": {
            "Revenues": {"units": {"USD": rev}},
            "NetIncomeLoss": {"units": {"USD": ni}},
            "EarningsPerShareDiluted": {"units": {"USD/shares": eps}},
            "StockholdersEquity": {"units": {"USD": eq}},
            "Liabilities": {"units": {"USD": li}},
        }},
    }


def test_sec_quarters_derive_q4_and_keep_first_reported():
    q = fu.quarterly_flow(synthetic_facts(), fu.REVENUE_TAGS)
    vals = dict(zip(q["end"].dt.strftime("%Y-%m-%d"), q["val"]))
    assert vals["2021-03-31"] == 100          # first-reported, not the restated 90
    assert vals["2021-12-31"] == 460 - 330    # Q4 = full year minus Q1..Q3
    assert q.loc[q["end"] == "2021-12-31", "available"].iloc[0] == pd.Timestamp("2022-02-15")


def test_fundamental_features_are_point_in_time():
    dates = pd.bdate_range("2021-06-01", "2022-06-30")
    close = pd.Series(50.0, index=dates)
    f = fu.fundamental_features(synthetic_facts(), dates, close)
    # TTM EPS first exists once the 10-K is filed on 15 Feb 2022.
    assert np.isnan(f.loc["2022-02-14", "pe_ratio"])
    assert f.loc["2022-02-15", "pe_ratio"] == pytest.approx(50 / 4.6)
    # After Q1 2022 is filed: TTM = 1.1 + 1.2 + 1.3 + 1.3 (derived Q4) = 4.9
    assert f.loc["2022-05-02", "pe_ratio"] == pytest.approx(50 / 4.9)
    assert f.loc["2022-05-02", "revenue_growth_yoy"] == pytest.approx(130 / 100 - 1)
    assert f.loc["2022-03-01", "liabilities_to_equity"] == pytest.approx(2.0)
    assert f.loc["2022-02-14", "days_since_report"] > 90


# ---------------------------------------------------------------------------
# News sentiment
# ---------------------------------------------------------------------------

from forecaster import news  # noqa: E402


def _timeline(values, start="2026-10-01"):
    dates = pd.date_range(start, periods=len(values), freq="D")
    return {"timeline": [{"series": "Average Tone",
                          "data": [{"date": d.strftime("%Y%m%dT%H%M%SZ"), "value": v} for d, v in zip(dates, values)]}]}


def test_parse_tone_timeline_and_shift():
    rng = np.random.default_rng(0)
    vals = list(rng.normal(-2, 0.2, 50)) + [-1.0] * 7  # news turns more positive in the last week
    tone = news.parse_tone_timeline(_timeline(vals))
    assert len(tone) == 57
    shift = news.tone_shift(tone)
    assert shift["shift"] > 2


def test_parse_articles_skips_unsafe_urls():
    out = news.parse_articles({"articles": [
        {"url": "https://example.com/a", "title": "ECB holds rates", "seendate": "20261217T101500Z", "domain": "example.com"},
        {"url": "javascript:alert(1)", "title": "bad"},
    ]})
    assert [a["title"] for a in out] == ["ECB holds rates"]


def test_pair_sentiment_direction(monkeypatch):
    rng = np.random.default_rng(1)
    flat = news.parse_tone_timeline(_timeline(list(rng.normal(-2, 0.2, 57))))
    better = news.parse_tone_timeline(_timeline(list(rng.normal(-2, 0.2, 50)) + [-1.0] * 7))
    monkeypatch.setattr(news, "currency_tone", lambda ccy: better if ccy == "EUR" else flat)
    s = news.pair_sentiment("EURUSD=X", with_headlines=False)
    assert s["label"] == "Bullish" and s["score"] > 0.5
    s = news.pair_sentiment("USDJPY=X", with_headlines=False)  # neither EUR: flat vs flat
    assert s["label"] == "Neutral"


def test_overall_lean_votes():
    assert news.overall_lean(0.60, 0.50, 5, "Bullish")["label"] == "Bullish"
    assert news.overall_lean(0.50, 0.50, 2, None)["label"] == "Neutral"
    assert news.overall_lean(0.45, 0.50, 0, "Neutral")["label"] == "Bearish"
