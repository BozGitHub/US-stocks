"""Rule-based trend and risk summaries (independent of the machine-learning model)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def trend_summary(px: pd.DataFrame) -> dict:
    c = px["close"]
    sma50, sma200 = c.rolling(50).mean(), c.rolling(200).mean()
    last = c.iloc[-1]
    score = 0
    checks = {
        "Price above 50-day average": last > sma50.iloc[-1],
        "Price above 200-day average": last > sma200.iloc[-1],
        "50-day average above 200-day": sma50.iloc[-1] > sma200.iloc[-1],
        "50-day average rising": sma50.iloc[-1] > sma50.iloc[-11],
        "Up over the last 3 months": c.iloc[-1] > c.iloc[-64] if len(c) > 64 else False,
    }
    score = sum(bool(v) for v in checks.values())
    label = {5: "Strong uptrend", 4: "Uptrend", 3: "Sideways / mixed", 2: "Sideways / mixed", 1: "Downtrend", 0: "Strong downtrend"}[score]
    return {
        "label": label,
        "score": score,
        "checks": {k: bool(v) for k, v in checks.items()},
        "ret_1m": float(c.iloc[-1] / c.iloc[-22] - 1) if len(c) > 22 else np.nan,
        "ret_3m": float(c.iloc[-1] / c.iloc[-64] - 1) if len(c) > 64 else np.nan,
        "ret_1y": float(c.iloc[-1] / c.iloc[-253] - 1) if len(c) > 253 else np.nan,
    }


def risk_summary(px: pd.DataFrame, spx: pd.Series | None = None, bands: tuple[float, float] = (0.20, 0.35)) -> dict:
    c = px["close"]
    r = np.log(c).diff()
    vol_60 = float(r.iloc[-60:].std() * np.sqrt(252))
    hist_vol = (r.rolling(60).std() * np.sqrt(252)).dropna()
    vol_pct = float((hist_vol < vol_60).mean()) if len(hist_vol) else np.nan
    last_year = c.iloc[-252:]
    max_dd = float((last_year / last_year.cummax() - 1).min())
    var95 = float(np.percentile(c.pct_change(5).dropna().iloc[-756:], 5))
    beta = np.nan
    if spx is not None:
        s = spx.reindex(c.index).ffill()
        rr, rm = c.pct_change().iloc[-252:], s.pct_change().iloc[-252:]
        if rm.var() > 0:
            beta = float(rr.cov(rm) / rm.var())
    # Absolute bands on annualised volatility, nudged by how unusual today's level is.
    if vol_60 < bands[0]:
        label = "Low"
    elif vol_60 < bands[1]:
        label = "Medium"
    else:
        label = "High"
    if label != "High" and vol_pct > 0.85:
        label = {"Low": "Medium", "Medium": "High"}[label]
    return {
        "label": label,
        "volatility_60d": vol_60,
        "volatility_percentile": vol_pct,
        "max_drawdown_1y": max_dd,
        "weekly_var_95": var95,
        "beta_1y": beta,
    }
