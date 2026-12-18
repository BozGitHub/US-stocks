"""Free data sources: Yahoo Finance prices, FRED macro series and SEC EDGAR company accounts.

Every download is cached on disk (see config.CACHE_HOURS) so the app stays quick
and polite to the free services.
"""

from __future__ import annotations

import io
import logging
import pickle
import time
from datetime import datetime, timezone
from typing import Callable

import numpy as np
import pandas as pd
import requests

from . import config

log = logging.getLogger(__name__)

_BROWSER_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


class DataUnavailable(RuntimeError):
    """Raised when a source cannot provide the requested data."""


# ---------------------------------------------------------------------------
# Disk cache
# ---------------------------------------------------------------------------

def _cached(key: str, fetch: Callable[[], object], hours: float | None = None):
    hours = config.CACHE_HOURS if hours is None else hours
    config.CACHE_DIR.mkdir(parents=True, exist_ok=True)
    safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in key)
    path = config.CACHE_DIR / f"{safe}.pkl"
    if path.exists() and (time.time() - path.stat().st_mtime) < hours * 3600:
        try:
            with path.open("rb") as fh:
                return pickle.load(fh)
        except Exception:  # corrupt cache file: fetch again
            pass
    value = fetch()
    with path.open("wb") as fh:
        pickle.dump(value, fh)
    return value


# Sources that failed in this process are not retried for every share.
_FAILED: set[str] = set()


def _get(url: str, headers: dict | None = None, params: dict | None = None, retries: int = 3, timeout: float = 30) -> requests.Response:
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, headers=headers, params=params, timeout=timeout)
            if resp.status_code == 429:
                time.sleep(2 * (attempt + 1))
                continue
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            last_exc = exc
            time.sleep(1 + attempt)
    raise DataUnavailable(f"Request failed for {url}: {last_exc}")


# ---------------------------------------------------------------------------
# Prices (Yahoo Finance chart endpoint: free, no key)
# ---------------------------------------------------------------------------

def _fetch_yahoo(symbol: str, start: str) -> pd.DataFrame:
    p1 = int(pd.Timestamp(start, tz="UTC").timestamp())
    p2 = int(datetime.now(timezone.utc).timestamp()) + 86400
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{requests.utils.quote(symbol)}"
    resp = _get(
        url,
        headers={"User-Agent": _BROWSER_UA},
        params={"period1": p1, "period2": p2, "interval": "1d", "events": "div,split", "includeAdjustedClose": "true"},
    )
    payload = resp.json().get("chart", {})
    if payload.get("error") or not payload.get("result"):
        raise DataUnavailable(f"Yahoo Finance has no data for {symbol}: {payload.get('error')}")
    res = payload["result"][0]
    ts = res.get("timestamp")
    if not ts:
        raise DataUnavailable(f"Yahoo Finance returned no prices for {symbol}")
    quote = res["indicators"]["quote"][0]
    tz = res.get("meta", {}).get("exchangeTimezoneName", "America/New_York")
    idx = pd.to_datetime(ts, unit="s", utc=True).tz_convert(tz).tz_localize(None).normalize()
    df = pd.DataFrame(
        {k: quote.get(k) for k in ("open", "high", "low", "close", "volume")}, index=idx, dtype="float64"
    )
    adj = res["indicators"].get("adjclose", [{}])[0].get("adjclose")
    df["adj_close"] = np.asarray(adj, dtype="float64") if adj else df["close"]
    df = df[~df.index.duplicated(keep="last")].dropna(subset=["close"]).sort_index()
    # Scale open/high/low to the dividend- and split-adjusted close.
    factor = df["adj_close"] / df["close"]
    for col in ("open", "high", "low"):
        df[col] = df[col] * factor
    df["close"] = df["adj_close"]
    df.index.name = "date"
    return df.drop(columns="adj_close")


def get_prices(symbol: str, start: str = config.DEFAULT_START) -> pd.DataFrame:
    """Daily OHLCV, adjusted for splits and dividends."""
    return _cached(f"yahoo_{symbol}_{start}", lambda: _fetch_yahoo(symbol, start))


def get_market_data(start: str = config.DEFAULT_START, extra: dict[str, str] | None = None) -> pd.DataFrame:
    """Close prices of the market-wide series in config.MARKET_SERIES (plus `extra`)."""
    series = dict(config.MARKET_SERIES)
    series.update(extra or {})
    closes = {}
    for name, symbol in series.items():
        try:
            closes[name] = get_prices(symbol, start)["close"]
        except DataUnavailable as exc:
            log.warning("Skipping market series %s: %s", symbol, exc)
    if not closes:
        raise DataUnavailable("No market data could be downloaded")
    return pd.DataFrame(closes).sort_index()


# ---------------------------------------------------------------------------
# FRED macro series
# ---------------------------------------------------------------------------

def _fetch_fred(series_id: str) -> pd.Series:
    if config.FRED_API_KEY:
        resp = _get(
            "https://api.stlouisfed.org/fred/series/observations",
            params={"series_id": series_id, "api_key": config.FRED_API_KEY, "file_type": "json"},
            retries=2,
            timeout=20,
        )
        obs = resp.json().get("observations", [])
        s = pd.Series(
            pd.to_numeric([o["value"] for o in obs], errors="coerce"),
            index=pd.to_datetime([o["date"] for o in obs]),
        )
    else:
        resp = _get(
            "https://fred.stlouisfed.org/graph/fredgraph.csv",
            headers={"User-Agent": _BROWSER_UA},
            params={"id": series_id},
            retries=2,
            timeout=20,
        )
        df = pd.read_csv(io.StringIO(resp.text))
        date_col = df.columns[0]
        s = pd.Series(pd.to_numeric(df[series_id], errors="coerce").values, index=pd.to_datetime(df[date_col]))
    s = s.dropna().sort_index()
    if s.empty:
        raise DataUnavailable(f"FRED returned no data for {series_id}")
    s.name = series_id
    return s


def get_fred_series(series_id: str) -> pd.Series:
    return _cached(f"fred_{series_id}", lambda: _fetch_fred(series_id))


def get_macro_data() -> dict[str, pd.Series]:
    """Each FRED series re-dated to when it became public (see config.FRED_SERIES lag_days)."""
    out = {}
    for sid, meta in config.FRED_SERIES.items():
        if f"fred_{sid}" in _FAILED:
            continue
        try:
            s = get_fred_series(sid)
        except DataUnavailable as exc:
            log.warning("Skipping FRED series %s: %s", sid, exc)
            _FAILED.add(f"fred_{sid}")
            continue
        out[sid] = s
    return out


# ---------------------------------------------------------------------------
# SEC EDGAR company accounts
# ---------------------------------------------------------------------------

def _sec_headers() -> dict:
    if not config.SEC_USER_AGENT:
        raise DataUnavailable("Set SEC_USER_AGENT in .env to download company accounts from SEC EDGAR")
    return {"User-Agent": config.SEC_USER_AGENT, "Accept-Encoding": "gzip, deflate"}


def get_cik(ticker: str) -> int:
    def fetch():
        resp = _get("https://www.sec.gov/files/company_tickers.json", headers=_sec_headers())
        return {row["ticker"].upper(): int(row["cik_str"]) for row in resp.json().values()}

    mapping = _cached("sec_company_tickers", fetch, hours=24 * 7)
    key = ticker.upper().replace("-", ".")
    cik = mapping.get(key) or mapping.get(ticker.upper().replace(".", "-"))
    if cik is None:
        raise DataUnavailable(f"{ticker} was not found in SEC EDGAR's ticker list")
    return cik


def get_company_facts(ticker: str) -> dict:
    cik = get_cik(ticker)

    def fetch():
        url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
        return _get(url, headers=_sec_headers()).json()

    return _cached(f"sec_facts_{cik}", fetch, hours=24)
