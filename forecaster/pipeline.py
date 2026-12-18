"""One call that gathers the data, builds features and runs the models for a ticker."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import pandas as pd

from . import config, data_sources as ds, news
from .analysis import risk_summary, trend_summary
from .features import build_dataset
from .fundamentals import fundamental_features, latest_snapshot
from .model import HorizonForecast, apply_skill_adjustment, current_forecast, evaluate_backtest, walk_forward

log = logging.getLogger(__name__)


@dataclass
class Analysis:
    ticker: str
    prices: pd.DataFrame
    dataset: pd.DataFrame
    features: list[str]
    trend: dict
    risk: dict
    forecasts: dict[str, HorizonForecast]
    fundamentals_snapshot: dict = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    asset_class: str = "share"
    news: dict | None = None
    lean: dict | None = None


def load_inputs(ticker: str, start: str, use_macro: bool = True, use_fundamentals: bool = True):
    notes: list[str] = []
    px = ds.get_prices(ticker, start)
    if len(px) < 500:
        raise ds.DataUnavailable(f"Only {len(px)} days of prices for {ticker}; at least two years are needed")

    sector = config.UNIVERSE.get(ticker, {}).get("sector")
    market = ds.get_market_data(start, extra={"sector": sector} if sector else None)
    sector_close = market.pop("sector") if "sector" in market else None
    missing = [k for k in config.MARKET_SERIES if k not in market]
    if missing:
        notes.append(f"Some market series could not be downloaded: {', '.join(missing)}")

    macro = {}
    if use_macro:
        macro = ds.get_macro_data()
        if len(macro) < len(config.FRED_SERIES):
            notes.append("Some FRED economic series could not be downloaded; the model ran without them.")

    fund, snapshot = None, {}
    if use_fundamentals and config.asset_class(ticker) == "share":
        try:
            facts = ds.get_company_facts(ticker)
            fund = fundamental_features(facts, px.index, px["close"])
            snapshot = latest_snapshot(facts)
        except ds.DataUnavailable as exc:
            notes.append(f"Company accounts not used: {exc}")
        except Exception as exc:  # unusual filings should never stop the price/macro model
            log.exception("Could not parse SEC data for %s", ticker)
            notes.append(f"Company accounts could not be parsed: {exc}")
    return px, market, sector_close, macro, fund, snapshot, notes


def analyse(
    ticker: str,
    start: str = config.DEFAULT_START,
    use_macro: bool = True,
    use_fundamentals: bool = True,
    run_backtest: bool = True,
    use_news: bool = True,
    news_headlines: bool = True,
    retrain_every: int = config.RETRAIN_EVERY,
    threshold: float = config.SIGNAL_THRESHOLD,
    progress=None,
) -> Analysis:
    ticker = ticker.strip().upper()
    px, market, sector_close, macro, fund, snapshot, notes = load_inputs(ticker, start, use_macro, use_fundamentals)
    data, feats = build_dataset(px, market, macro, fund, sector_close)

    forecasts = {}
    n_h = len(config.HORIZONS)
    for i, (label, h) in enumerate(config.HORIZONS.items()):
        fc = current_forecast(data, feats, label, h)
        if run_backtest:
            sub = None
            if progress:
                sub = lambda frac, i=i: progress((i + frac) / n_h, f"Back-testing the {list(config.HORIZONS)[i]} model")
            bt = walk_forward(data, feats, h, retrain_every=retrain_every, progress=sub)
            fc.backtest = bt
            fc.metrics, fc.equity, fc.calibration = evaluate_backtest(bt, h, threshold)
            apply_skill_adjustment(fc)
        forecasts[label] = fc

    cls = config.asset_class(ticker)
    trend = trend_summary(px)
    sentiment = None
    if use_news and cls == "fx" and ticker in config.FX_PAIRS:
        try:
            sentiment = news.pair_sentiment(ticker, with_headlines=news_headlines)
        except ds.DataUnavailable as exc:
            notes.append(f"News sentiment not available: {exc}")
        except Exception as exc:  # news must never stop the forecast
            log.exception("News sentiment failed for %s", ticker)
            notes.append(f"News sentiment failed: {exc}")
    month = forecasts.get("1 month") or next(iter(forecasts.values()))
    lean = news.overall_lean(month.prob_up, month.base_rate, trend["score"], sentiment["label"] if sentiment else None)

    return Analysis(
        ticker=ticker,
        prices=px,
        dataset=data,
        features=feats,
        trend=trend,
        risk=risk_summary(px, market.get("spx"), config.RISK_BANDS[cls]),
        forecasts=forecasts,
        fundamentals_snapshot=snapshot,
        notes=notes,
        asset_class=cls,
        news=sentiment,
        lean=lean,
    )
