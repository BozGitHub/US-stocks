"""News sentiment from the GDELT DOC 2.0 API (free, no key).

GDELT scores the tone of worldwide online news (roughly -10 very negative to
+10 very positive; most news sits a little below zero). For each currency we
track the daily average tone of English-language articles about it and its
central bank. What matters is the *change*: news about a currency turning
more positive than usual is read as supportive for that currency.

For a pair such as EUR/USD the news score is
    (recent tone change for EUR) - (recent tone change for USD)
so a positive score leans bullish for the pair (base currency stronger).

GDELT only searches the last three months, so this signal cannot be
back-tested here; the daily job saves each day's scores to
results/news_history.csv so a history builds up for testing later.
"""

from __future__ import annotations

import logging
import time

import pandas as pd
import requests

from . import config
from .data_sources import _BROWSER_UA, DataUnavailable, _cached

log = logging.getLogger(__name__)

GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
_last_call = 0.0
_failures = 0
ATTEMPTS = 4  # per request; the web app uses fewer so pages don't hang


def _gdelt(params: dict) -> dict:
    """One GDELT request, spaced at least 5 seconds apart as GDELT asks.

    GDELT answers "too many requests" (HTTP 429) when an address calls too
    often, which happens on shared cloud servers, so that is waited out with
    growing pauses. GDELT is only treated as unreachable for the rest of the
    run after three requests have failed.
    """
    global _last_call, _failures
    if _failures >= 3:
        raise DataUnavailable("GDELT news could not be reached earlier in this run")
    problem = "no answer"
    for attempt in range(ATTEMPTS):
        wait = (5.5 if attempt == 0 else 15 * attempt) - (time.time() - _last_call)
        if wait > 0:
            time.sleep(wait)
        _last_call = time.time()
        try:
            resp = requests.get(GDELT_URL, params={**params, "format": "json"},
                                headers={"User-Agent": _BROWSER_UA}, timeout=45 if ATTEMPTS > 2 else 20)
        except requests.RequestException as exc:
            problem = str(exc)
            continue
        if resp.status_code == 429:
            problem = "too many requests (HTTP 429)"
            continue
        if resp.status_code >= 400:
            problem = f"HTTP {resp.status_code}"
            continue
        try:
            return resp.json()
        except ValueError:
            # GDELT answers errors (bad query, rate limit) as plain text.
            problem = resp.text.strip()[:200] or "empty answer"
    _failures += 1
    log.warning("GDELT request failed: %s", problem)
    raise DataUnavailable(f"GDELT news could not be reached ({problem})")


def parse_tone_timeline(payload: dict) -> pd.Series:
    """Daily average tone from a mode=timelinetone answer."""
    rows = []
    for series in payload.get("timeline", []) or []:
        for point in series.get("data", []) or []:
            try:
                rows.append((pd.to_datetime(point["date"], format="%Y%m%dT%H%M%SZ"), float(point["value"])))
            except (KeyError, ValueError, TypeError):
                continue
        break  # the first series is the average tone
    if not rows:
        return pd.Series(dtype=float)
    s = pd.Series(dict(rows)).sort_index()
    return s.groupby(s.index.normalize()).mean()


def parse_articles(payload: dict) -> list[dict]:
    out = []
    for a in payload.get("articles", []) or []:
        url = a.get("url", "")
        if not str(url).startswith(("https://", "http://")):
            continue
        try:
            seen = pd.to_datetime(a.get("seendate"), format="%Y%m%dT%H%M%SZ")
        except (ValueError, TypeError):
            seen = pd.NaT
        out.append({"title": (a.get("title") or "").strip(), "url": url, "domain": a.get("domain", ""),
                    "seen": None if pd.isna(seen) else seen.isoformat()})
    return out


def currency_tone(ccy: str, days: int = 60) -> pd.Series:
    query = f"{config.CURRENCY_NEWS_QUERIES[ccy]} sourcelang:english"
    payload = _cached(
        f"gdelt_tone_{ccy}_{days}",
        lambda: _gdelt({"query": query, "mode": "timelinetone", "timespan": f"{days}d"}),
        hours=6,
    )
    s = parse_tone_timeline(payload)
    if s.empty:
        raise DataUnavailable(f"GDELT returned no news tone for {ccy}")
    return s


def currency_headlines(ccy: str, n: int = 8) -> list[dict]:
    query = f"{config.CURRENCY_NEWS_QUERIES[ccy]} sourcelang:english"
    payload = _cached(
        f"gdelt_articles_{ccy}",
        lambda: _gdelt({"query": query, "mode": "artlist", "maxrecords": n, "sort": "datedesc", "timespan": "3d"}),
        hours=6,
    )
    return parse_articles(payload)[:n]


def tone_shift(tone: pd.Series, recent_days: int = 7) -> dict:
    """Recent average tone compared with the weeks before, in standard deviations."""
    tone = tone.dropna()
    if len(tone) < recent_days + 14:
        raise DataUnavailable("Not enough news history to judge a change in tone")
    recent = tone.iloc[-recent_days:]
    before = tone.iloc[:-recent_days]
    sd = float(before.std()) or 1e-9
    return {
        "recent_tone": float(recent.mean()),
        "usual_tone": float(before.mean()),
        "shift": float((recent.mean() - before.mean()) / sd),
    }


def pair_sentiment(ticker: str, with_headlines: bool = True) -> dict:
    """News sentiment for an FX pair: score > 0 leans bullish (base currency stronger)."""
    pair = config.FX_PAIRS.get(ticker.upper())
    if pair is None:
        raise DataUnavailable(f"No news set-up for {ticker}")
    base, quote = pair["base"], pair["quote"]
    tb, tq = currency_tone(base), currency_tone(quote)
    sb, sq = tone_shift(tb), tone_shift(tq)
    score = sb["shift"] - sq["shift"]
    if score >= 0.5:
        label = "Bullish"
    elif score <= -0.5:
        label = "Bearish"
    else:
        label = "Neutral"
    out = {
        "score": round(score, 3),
        "label": label,
        "base": base,
        "quote": quote,
        "base_shift": round(sb["shift"], 3),
        "quote_shift": round(sq["shift"], 3),
        "base_tone": round(sb["recent_tone"], 3),
        "quote_tone": round(sq["recent_tone"], 3),
        "tone_daily": pd.DataFrame({base: tb, quote: tq}).dropna(how="all"),
        "headlines": {},
    }
    if with_headlines:
        for ccy in (base, quote):
            try:
                out["headlines"][ccy] = currency_headlines(ccy)
            except DataUnavailable as exc:
                log.warning("No headlines for %s: %s", ccy, exc)
    return out


def describe_sentiment(s: dict) -> str:
    def word(shift):
        if shift >= 0.5:
            return "more positive than usual"
        if shift <= -0.5:
            return "more negative than usual"
        return "about as usual"

    return (
        f"Over the last week, news about {s['base']} has been {word(s['base_shift'])} and news about "
        f"{s['quote']} {word(s['quote_shift'])}, so the news leans **{s['label'].lower()}** for the pair "
        f"(score {s['score']:+.2f}; above +0.5 bullish, below -0.5 bearish)."
    )


def overall_lean(prob_up: float, base_rate: float, trend_score: int, news_label: str | None) -> dict:
    """Combine the model, the trend and the news into one bullish/bearish lean.

    Each part votes +1 (bullish), -1 (bearish) or 0. This is a summary of the
    three readings, not a separate forecast, and it has not been back-tested.
    """
    edge = prob_up - base_rate
    votes = {
        "Model": 1 if edge >= 0.02 else -1 if edge <= -0.02 else 0,
        "Trend": 1 if trend_score >= 4 else -1 if trend_score <= 1 else 0,
    }
    if news_label is not None:
        votes["News"] = {"Bullish": 1, "Bearish": -1}.get(news_label, 0)
    total = sum(votes.values())
    if total >= 2:
        label = "Bullish"
    elif total == 1:
        label = "Leaning bullish"
    elif total == -1:
        label = "Leaning bearish"
    elif total <= -2:
        label = "Bearish"
    else:
        label = "Neutral"
    return {"label": label, "votes": votes, "score": total}


def history_row(ticker: str, s: dict, as_of: pd.Timestamp) -> dict:
    return {
        "date": pd.Timestamp(as_of).date().isoformat(),
        "ticker": ticker,
        "news_score": s["score"],
        "base_shift": s["base_shift"],
        "quote_shift": s["quote_shift"],
        "base_tone": s["base_tone"],
        "quote_tone": s["quote_tone"],
    }

