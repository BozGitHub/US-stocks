"""Feature engineering: technical indicators, market context, macro and fundamentals.

Every feature on row t uses only information available at the close of day t.
Targets look forward (t+1 .. t+h) and are kept in separate columns.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import config

# Plain-English descriptions shown in the app's "key factors" view.
FEATURE_DESCRIPTIONS: dict[str, str] = {
    "ret_1d": "Return over the last day",
    "ret_5d": "Return over the last week",
    "ret_20d": "Return over the last month",
    "ret_60d": "Return over the last 3 months",
    "ret_120d": "Return over the last 6 months",
    "ret_250d": "Return over the last year",
    "dist_sma20": "Price vs 20-day average",
    "dist_sma50": "Price vs 50-day average",
    "dist_sma200": "Price vs 200-day average",
    "sma50_vs_sma200": "50-day vs 200-day average (golden/death cross)",
    "sma50_slope": "Slope of the 50-day average",
    "rsi_14": "RSI (14-day momentum oscillator)",
    "macd_hist": "MACD histogram (momentum change)",
    "bb_pctb": "Position within Bollinger bands",
    "atr_pct": "Average true range (% of price)",
    "vol_20d": "Volatility, last month (annualised)",
    "vol_60d": "Volatility, last 3 months (annualised)",
    "vol_ratio": "Short vs long-term volatility",
    "volume_z": "Trading volume vs its usual level",
    "volume_trend": "Volume trend (20-day vs 60-day)",
    "dist_52w_high": "Distance below the 52-week high",
    "dist_52w_low": "Distance above the 52-week low",
    "beta_120d": "Beta to the S&P 500 (6 months)",
    "rel_spx_20d": "Return vs S&P 500, last month",
    "rel_spx_60d": "Return vs S&P 500, last 3 months",
    "rel_sector_20d": "Return vs its sector, last month",
    "rel_sector_60d": "Return vs its sector, last 3 months",
    "spx_ret_20d": "S&P 500 return, last month",
    "spx_dist_sma200": "S&P 500 vs its 200-day average",
    "spx_vol_20d": "S&P 500 volatility, last month",
    "vix": "VIX volatility index level",
    "vix_chg_20d": "Change in VIX over the last month",
    "tnx": "10-year Treasury yield",
    "tnx_chg_20d": "Change in 10-year yield, last month",
    "yield_curve": "10-year yield minus 3-month bill yield",
    "dxy_ret_20d": "US dollar index, last month",
    "oil_ret_20d": "Crude oil, last month",
    "gold_ret_20d": "Gold, last month",
    "hyg_ret_20d": "High-yield bonds, last month (credit appetite)",
    "T10Y2Y": "10-year minus 2-year Treasury spread",
    "BAA10Y": "Corporate credit spread (Baa minus 10y)",
    "FEDFUNDS": "Fed funds interest rate",
    "fedfunds_chg_6m": "Change in Fed funds rate over 6 months",
    "cpi_yoy": "Inflation (CPI, year on year)",
    "UNRATE": "Unemployment rate",
    "unrate_chg_3m": "Change in unemployment over 3 months",
    "gdp_yoy": "Real GDP growth (year on year)",
    "revenue_growth_yoy": "Revenue growth (latest quarter, year on year)",
    "eps_growth_yoy": "Earnings per share growth (year on year)",
    "net_margin": "Net profit margin (trailing 12 months)",
    "earnings_yield": "Earnings yield (EPS / price)",
    "pe_ratio": "Price / earnings ratio",
    "liabilities_to_equity": "Liabilities to shareholders' equity",
    "return_on_assets": "Return on assets",
    "days_since_report": "Days since the last quarterly report",
}


def describe(feature: str) -> str:
    return FEATURE_DESCRIPTIONS.get(feature, feature)


def _rsi(close: pd.Series, n: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def technical_features(px: pd.DataFrame) -> pd.DataFrame:
    """Indicators from one share's own price and volume history."""
    c, h, l, v = px["close"], px["high"], px["low"], px["volume"]
    f = pd.DataFrame(index=px.index)
    logret = np.log(c).diff()

    for n in (1, 5, 20, 60, 120, 250):
        f[f"ret_{n}d"] = c.pct_change(n)

    sma20, sma50, sma200 = c.rolling(20).mean(), c.rolling(50).mean(), c.rolling(200).mean()
    f["dist_sma20"] = c / sma20 - 1
    f["dist_sma50"] = c / sma50 - 1
    f["dist_sma200"] = c / sma200 - 1
    f["sma50_vs_sma200"] = sma50 / sma200 - 1
    f["sma50_slope"] = sma50.pct_change(10)

    f["rsi_14"] = _rsi(c)
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    f["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / c
    std20 = c.rolling(20).std()
    f["bb_pctb"] = (c - (sma20 - 2 * std20)) / (4 * std20)

    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    f["atr_pct"] = tr.rolling(14).mean() / c
    f["vol_20d"] = logret.rolling(20).std() * np.sqrt(252)
    f["vol_60d"] = logret.rolling(60).std() * np.sqrt(252)
    f["vol_ratio"] = f["vol_20d"] / f["vol_60d"]

    logv = np.log1p(v.where(v > 0))
    f["volume_z"] = (logv - logv.rolling(60).mean()) / logv.rolling(60).std()
    f["volume_trend"] = v.rolling(20).mean() / v.rolling(60).mean() - 1

    f["dist_52w_high"] = c / c.rolling(252, min_periods=120).max() - 1
    f["dist_52w_low"] = c / c.rolling(252, min_periods=120).min() - 1

    return f


def market_features(market: pd.DataFrame) -> pd.DataFrame:
    """Context features from indexes, yields, currency and commodities."""
    m = pd.DataFrame(index=market.index)
    if "spx" in market:
        spx = market["spx"]
        m["spx_ret_20d"] = spx.pct_change(20)
        m["spx_dist_sma200"] = spx / spx.rolling(200).mean() - 1
        m["spx_vol_20d"] = np.log(spx).diff().rolling(20).std() * np.sqrt(252)
    if "vix" in market:
        m["vix"] = market["vix"]
        m["vix_chg_20d"] = market["vix"].diff(20)
    if "tnx" in market:
        m["tnx"] = market["tnx"]
        m["tnx_chg_20d"] = market["tnx"].diff(20)
        if "irx" in market:
            m["yield_curve"] = market["tnx"] - market["irx"]
    for name in ("dxy", "oil", "gold", "hyg"):
        if name in market:
            m[f"{name}_ret_20d"] = market[name].pct_change(20)
    return m


def macro_features(macro: dict[str, pd.Series], dates: pd.DatetimeIndex) -> pd.DataFrame:
    """FRED series re-dated to their publication date, then carried forward daily."""
    out = pd.DataFrame(index=dates)
    if not macro:
        return out

    def public(series_id: str, transform=None) -> pd.Series:
        s = macro[series_id]
        if transform is not None:
            s = transform(s)
        lag = config.FRED_SERIES[series_id]["lag_days"]
        s = s.copy()
        s.index = s.index + pd.Timedelta(days=lag)
        s = s[~s.index.duplicated(keep="last")].sort_index()
        return s.reindex(s.index.union(dates)).ffill().reindex(dates)

    for sid in ("T10Y2Y", "BAA10Y", "FEDFUNDS", "UNRATE"):
        if sid in macro:
            out[sid] = public(sid)
    if "FEDFUNDS" in macro:
        out["fedfunds_chg_6m"] = public("FEDFUNDS", lambda s: s.diff(6))
    if "UNRATE" in macro:
        out["unrate_chg_3m"] = public("UNRATE", lambda s: s.diff(3))
    if "CPIAUCSL" in macro:
        out["cpi_yoy"] = public("CPIAUCSL", lambda s: s.pct_change(12))
    if "GDPC1" in macro:
        out["gdp_yoy"] = public("GDPC1", lambda s: s.pct_change(4))
    return out


def relative_features(close: pd.Series, market: pd.DataFrame, sector_close: pd.Series | None) -> pd.DataFrame:
    f = pd.DataFrame(index=close.index)
    r = close.pct_change()
    if "spx" in market:
        spx = market["spx"].reindex(close.index).ffill()
        rm = spx.pct_change()
        f["beta_120d"] = r.rolling(120).cov(rm) / rm.rolling(120).var()
        f["rel_spx_20d"] = close.pct_change(20) - spx.pct_change(20)
        f["rel_spx_60d"] = close.pct_change(60) - spx.pct_change(60)
    if sector_close is not None:
        sec = sector_close.reindex(close.index).ffill()
        f["rel_sector_20d"] = close.pct_change(20) - sec.pct_change(20)
        f["rel_sector_60d"] = close.pct_change(60) - sec.pct_change(60)
    return f


def add_targets(df: pd.DataFrame, close: pd.Series, horizons: dict[str, int]) -> pd.DataFrame:
    for h in horizons.values():
        fwd = close.shift(-h) / close - 1
        df[f"fwd_ret_{h}d"] = fwd
        df[f"up_{h}d"] = (fwd > 0).astype(float).where(fwd.notna())
    return df


def build_dataset(
    px: pd.DataFrame,
    market: pd.DataFrame | None = None,
    macro: dict[str, pd.Series] | None = None,
    fundamentals: pd.DataFrame | None = None,
    sector_close: pd.Series | None = None,
    horizons: dict[str, int] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    """Return (dataset, feature_columns). Rows are trading days of the share."""
    horizons = horizons or config.HORIZONS
    px = px.sort_index()
    parts = [technical_features(px)]
    if market is not None and not market.empty:
        market = market.sort_index().ffill()
        mk = market_features(market).reindex(market.index.union(px.index)).ffill().reindex(px.index)
        parts.append(mk)
        parts.append(relative_features(px["close"], market, sector_close))
    if macro:
        parts.append(macro_features(macro, px.index))
    if fundamentals is not None and not fundamentals.empty:
        parts.append(fundamentals.reindex(px.index))
    feats = pd.concat(parts, axis=1)
    feats = feats.loc[:, ~feats.columns.duplicated()]
    feats = feats.replace([np.inf, -np.inf], np.nan)
    # Drop features that are almost entirely missing (e.g. no SEC data for this ticker).
    keep = [c for c in feats.columns if feats[c].notna().mean() > 0.3]
    feats = feats[keep]

    data = feats.copy()
    data["close"] = px["close"]
    data = add_targets(data, px["close"], horizons)
    # Need about a year of history before the indicators are meaningful.
    data = data.iloc[250:] if len(data) > 400 else data
    return data, keep
