"""Central settings: the share universe, market and macro series, and model defaults."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

CACHE_DIR = Path(os.getenv("FORECASTER_CACHE_DIR", PROJECT_ROOT / "data" / "cache"))
CACHE_HOURS = float(os.getenv("FORECASTER_CACHE_HOURS", "12"))

# SEC asks every automated client to identify itself with a name and contact email.
# Without it, company accounts are skipped and the app runs on price and macro data only.
def _setting(name: str) -> str:
    """From the environment / .env, or from Streamlit Cloud's Secrets box."""
    value = os.getenv(name, "")
    if not value:
        try:
            import streamlit as st

            value = str(st.secrets.get(name, ""))
        except Exception:  # not running under Streamlit, or no secrets file
            value = ""
    # Phones often turn straight quotes into curly ones; strip any stray quotes.
    return value.strip().strip('"\'“”‘’').strip()


SEC_USER_AGENT = _setting("SEC_USER_AGENT")

# Optional. Without a key, FRED data is read from its public CSV download instead.
FRED_API_KEY = _setting("FRED_API_KEY")

# ---------------------------------------------------------------------------
# First-release universe: 30 large, liquid US shares, each with its sector ETF.
# Any other US ticker can still be typed into the app.
# ---------------------------------------------------------------------------
UNIVERSE: dict[str, dict[str, str]] = {
    "AAPL": {"name": "Apple", "sector": "XLK"},
    "MSFT": {"name": "Microsoft", "sector": "XLK"},
    "NVDA": {"name": "NVIDIA", "sector": "XLK"},
    "ORCL": {"name": "Oracle", "sector": "XLK"},
    "CSCO": {"name": "Cisco Systems", "sector": "XLK"},
    "INTC": {"name": "Intel", "sector": "XLK"},
    "GOOGL": {"name": "Alphabet", "sector": "XLC"},
    "META": {"name": "Meta Platforms", "sector": "XLC"},
    "NFLX": {"name": "Netflix", "sector": "XLC"},
    "DIS": {"name": "Walt Disney", "sector": "XLC"},
    "AMZN": {"name": "Amazon", "sector": "XLY"},
    "TSLA": {"name": "Tesla", "sector": "XLY"},
    "HD": {"name": "Home Depot", "sector": "XLY"},
    "JPM": {"name": "JPMorgan Chase", "sector": "XLF"},
    "BAC": {"name": "Bank of America", "sector": "XLF"},
    "V": {"name": "Visa", "sector": "XLF"},
    "MA": {"name": "Mastercard", "sector": "XLF"},
    "JNJ": {"name": "Johnson & Johnson", "sector": "XLV"},
    "UNH": {"name": "UnitedHealth", "sector": "XLV"},
    "PFE": {"name": "Pfizer", "sector": "XLV"},
    "MRK": {"name": "Merck", "sector": "XLV"},
    "XOM": {"name": "Exxon Mobil", "sector": "XLE"},
    "CVX": {"name": "Chevron", "sector": "XLE"},
    "PG": {"name": "Procter & Gamble", "sector": "XLP"},
    "KO": {"name": "Coca-Cola", "sector": "XLP"},
    "PEP": {"name": "PepsiCo", "sector": "XLP"},
    "WMT": {"name": "Walmart", "sector": "XLP"},
    "COST": {"name": "Costco", "sector": "XLP"},
    "CAT": {"name": "Caterpillar", "sector": "XLI"},
    "BA": {"name": "Boeing", "sector": "XLI"},
}

SECTOR_NAMES = {
    "XLK": "Technology", "XLC": "Communication Services", "XLY": "Consumer Discretionary",
    "XLF": "Financials", "XLV": "Health Care", "XLE": "Energy", "XLP": "Consumer Staples",
    "XLI": "Industrials", "XLB": "Materials", "XLU": "Utilities", "XLRE": "Real Estate",
}

# Major US dollar currency pairs (Yahoo Finance symbols). "Bullish" means the
# first currency (base) is expected to strengthen against the second (quote).
FX_PAIRS: dict[str, dict[str, str]] = {
    "EURUSD=X": {"name": "EUR/USD", "base": "EUR", "quote": "USD"},
    "GBPUSD=X": {"name": "GBP/USD", "base": "GBP", "quote": "USD"},
    "USDJPY=X": {"name": "USD/JPY", "base": "USD", "quote": "JPY"},
    "AUDUSD=X": {"name": "AUD/USD", "base": "AUD", "quote": "USD"},
    "USDCAD=X": {"name": "USD/CAD", "base": "USD", "quote": "CAD"},
    "USDCHF=X": {"name": "USD/CHF", "base": "USD", "quote": "CHF"},
    "NZDUSD=X": {"name": "NZD/USD", "base": "NZD", "quote": "USD"},
}

# News searches (GDELT) for each currency: its name and its central bank.
CURRENCY_NEWS_QUERIES: dict[str, str] = {
    "USD": '("Federal Reserve" OR "US dollar" OR "U.S. dollar")',
    "EUR": '("European Central Bank" OR "eurozone" OR "euro zone")',
    "GBP": '("Bank of England" OR "pound sterling" OR "UK economy")',
    "JPY": '("Bank of Japan" OR "Japanese yen" OR "Japan economy")',
    "AUD": '("Reserve Bank of Australia" OR "Australian dollar" OR "Australian economy")',
    "CAD": '("Bank of Canada" OR "Canadian dollar" OR "Canadian economy")',
    "CHF": '("Swiss National Bank" OR "Swiss franc" OR "Swiss economy")',
    "NZD": '("Reserve Bank of New Zealand" OR "New Zealand dollar" OR "New Zealand economy")',
}

# Annualised-volatility bands for the risk label, by asset class.
RISK_BANDS = {"share": (0.20, 0.35), "fx": (0.07, 0.12)}


def asset_class(ticker: str) -> str:
    return "fx" if ticker.upper() in FX_PAIRS or ticker.upper().endswith("=X") else "share"


def display_name(ticker: str) -> str:
    t = ticker.upper()
    if t in FX_PAIRS:
        return FX_PAIRS[t]["name"]
    return UNIVERSE.get(t, {}).get("name", "")


# Market-wide series from Yahoo Finance: indexes, yields, currency and commodities.
MARKET_SERIES: dict[str, str] = {
    "spx": "^GSPC",       # S&P 500
    "vix": "^VIX",        # volatility index
    "tnx": "^TNX",        # 10-year Treasury yield (x10 in old data; used as level/change)
    "irx": "^IRX",        # 13-week Treasury bill yield
    "dxy": "DX-Y.NYB",    # US dollar index
    "oil": "CL=F",        # WTI crude oil futures
    "gold": "GC=F",       # gold futures
    "hyg": "HYG",         # high-yield corporate bond ETF (credit appetite)
}

# FRED series with the delay (days) between the date FRED stamps on an
# observation and when it was actually published, so no feature uses
# figures that were not yet public on that day.
FRED_SERIES: dict[str, dict] = {
    "T10Y2Y": {"label": "10y minus 2y Treasury spread", "lag_days": 1},
    "BAA10Y": {"label": "Baa corporate minus 10y Treasury spread", "lag_days": 1},
    "FEDFUNDS": {"label": "Fed funds rate", "lag_days": 32},
    "CPIAUCSL": {"label": "Consumer price index", "lag_days": 45},
    "UNRATE": {"label": "Unemployment rate", "lag_days": 36},
    "GDPC1": {"label": "Real GDP", "lag_days": 120},
}

HORIZONS: dict[str, int] = {"1 week": 5, "1 month": 20}

DEFAULT_START = "2007-01-01"
MIN_TRAIN_DAYS = 750          # about three years before the first back-test prediction
RETRAIN_EVERY = 63            # walk-forward: refit roughly once a quarter
SIGNAL_THRESHOLD = 0.55       # back-test "long" signal when P(up) is at least this

XGB_CLASSIFIER_PARAMS = dict(
    n_estimators=150,
    max_depth=2,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.5,
    min_child_weight=100,
    reg_lambda=5.0,
    eval_metric="logloss",
    tree_method="hist",
    n_jobs=-1,
)

XGB_QUANTILE_PARAMS = dict(
    n_estimators=150,
    max_depth=2,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.5,
    min_child_weight=100,
    tree_method="hist",
    n_jobs=-1,
)

QUANTILES = (0.1, 0.5, 0.9)
