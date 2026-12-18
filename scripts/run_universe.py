"""Analyse every share in the universe and save the results.

    python scripts/run_universe.py                # all shares in config.UNIVERSE
    python scripts/run_universe.py AAPL MSFT      # just these
    python scripts/run_universe.py --no-backtest  # faster, but probabilities are not skill-adjusted

Writes results/summary.csv (one row per share) and results/results.json
(everything the summary shows, plus top factors and a year of prices).
The Streamlit app's "Universe results" view reads these files.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forecaster import config  # noqa: E402
from forecaster.model import skill_label  # noqa: E402
from forecaster.news import describe_sentiment, history_row  # noqa: E402
from forecaster.pipeline import analyse  # noqa: E402
from forecaster.reports import DISCLAIMER  # noqa: E402


def _num(x, digits=4):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return None if x != x else round(x, digits)


def summarise(a) -> dict:
    px = a.prices["close"]
    weekly = px.iloc[-260:].resample("W-FRI").last().dropna()
    out = {
        "ticker": a.ticker,
        "name": config.display_name(a.ticker) or a.fundamentals_snapshot.get("name", ""),
        "asset_class": a.asset_class,
        "sector": "Forex" if a.asset_class == "fx" else config.SECTOR_NAMES.get(config.UNIVERSE.get(a.ticker, {}).get("sector", ""), ""),
        "as_of": a.prices.index[-1].date().isoformat(),
        "last_close": _num(px.iloc[-1], 2),
        "trend": a.trend["label"],
        "trend_score": a.trend["score"],
        "ret_1m": _num(a.trend["ret_1m"]),
        "ret_3m": _num(a.trend["ret_3m"]),
        "ret_1y": _num(a.trend["ret_1y"]),
        "risk": a.risk["label"],
        "volatility": _num(a.risk["volatility_60d"]),
        "max_drawdown_1y": _num(a.risk["max_drawdown_1y"]),
        "beta": _num(a.risk["beta_1y"], 2),
        "prices_1y": [[d.date().isoformat(), _num(v, 2)] for d, v in weekly.items()],
        "notes": a.notes,
        "lean": a.lean,
        "news": None,
        "horizons": {},
    }
    if a.news:
        out["news"] = {k: a.news[k] for k in ("score", "label", "base", "quote", "base_shift", "quote_shift", "base_tone", "quote_tone")}
        out["news"]["summary"] = describe_sentiment(a.news)
        out["news"]["headlines"] = {c: h[:4] for c, h in a.news.get("headlines", {}).items()}
    for label, fc in a.forecasts.items():
        top = fc.contributions.head(5)
        out["horizons"][label] = {
            "days": fc.horizon,
            "prob_up": _num(fc.prob_up),
            "prob_raw": _num(fc.prob_raw),
            "base_rate": _num(fc.base_rate),
            "skill_weight": _num(fc.skill_weight),
            "skill": skill_label(fc),
            "q_low": _num(fc.q_low),
            "q_mid": _num(fc.q_mid),
            "q_high": _num(fc.q_high),
            "auc": _num(fc.metrics.get("ROC AUC (0.5 = no skill)")),
            "coverage": _num(fc.metrics.get("Range coverage (target 80%)")),
            "backtest_days": fc.metrics.get("Out-of-sample days"),
            "strategy_cagr": _num(fc.metrics.get("Model long/cash: annualised return")),
            "buy_hold_cagr": _num(fc.metrics.get("Buy and hold: annualised return")),
            "top_factors": [
                {"factor": r.description, "direction": "up" if r.contribution > 0 else "down", "effect": _num(r.contribution, 3)}
                for r in top.itertuples()
            ],
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tickers", nargs="*", help="Tickers (default: every share and FX pair)")
    parser.add_argument("--assets", default="shares,fx", help="Which groups to run by default: shares, fx or both")
    parser.add_argument("--no-news", action="store_true")
    parser.add_argument("--no-backtest", action="store_true")
    parser.add_argument("--no-macro", action="store_true")
    parser.add_argument("--no-fundamentals", action="store_true")
    parser.add_argument("--start", default=config.DEFAULT_START)
    parser.add_argument("--retrain-every", type=int, default=config.RETRAIN_EVERY,
                        help="Trading days between refits in the back-test (higher is faster)")
    parser.add_argument("--out", default=str(config.PROJECT_ROOT / "results"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    groups = {g.strip() for g in args.assets.split(",")}
    default = (list(config.UNIVERSE) if "shares" in groups else []) + (list(config.FX_PAIRS) if "fx" in groups else [])
    tickers = [t.upper() for t in args.tickers] or default
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    results, failures, news_rows = [], {}, []
    for i, t in enumerate(tickers, 1):
        t0 = time.time()
        try:
            a = analyse(
                t,
                start=args.start,
                use_macro=not args.no_macro,
                use_fundamentals=not args.no_fundamentals,
                run_backtest=not args.no_backtest,
                use_news=not args.no_news,
                news_headlines=False,  # fewer GDELT calls; the site fetches headlines live
                retrain_every=args.retrain_every,
            )
            results.append(summarise(a))
            if a.news:
                news_rows.append(history_row(a.ticker, a.news, a.prices.index[-1]))
            print(f"[{i}/{len(tickers)}] {t}: done in {time.time() - t0:.0f}s", flush=True)
        except Exception as exc:  # keep going; report at the end
            failures[t] = str(exc)
            print(f"[{i}/{len(tickers)}] {t}: FAILED ({exc})", flush=True)

    rows = []
    for r in results:
        row = {"Ticker": r["ticker"], "Name": r["name"], "Type": "Forex" if r["asset_class"] == "fx" else "Share",
               "Sector": r["sector"], "Close": r["last_close"], "Lean": r["lean"]["label"],
               "News": r["news"]["label"] if r["news"] else None,
               "Trend": r["trend"], "Risk": r["risk"], "Vol (ann.)": r["volatility"], "3m return": r["ret_3m"]}
        for label, h in r["horizons"].items():
            row[f"P(up) {label}"] = h["prob_up"]
            row[f"Usual rate {label}"] = h["base_rate"]
            row[f"Low {label}"] = h["q_low"]
            row[f"Mid {label}"] = h["q_mid"]
            row[f"High {label}"] = h["q_high"]
            row[f"Skill {label}"] = h["skill"]
            row[f"AUC {label}"] = h["auc"]
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_dir / "summary.csv", index=False)

    payload = {
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "data_up_to": max((r["as_of"] for r in results), default=None),
        "settings": {
            "macro": not args.no_macro,
            "fundamentals": not args.no_fundamentals,
            "backtest": not args.no_backtest,
            "news": not args.no_news,
            "retrain_every": args.retrain_every,
        },
        "disclaimer": DISCLAIMER,
        "results": results,
        "failures": failures,
    }
    (out_dir / "results.json").write_text(json.dumps(payload, indent=1))

    # Keep a running history of the news scores so the signal can be tested later.
    if news_rows:
        hist_path = out_dir / "news_history.csv"
        new = pd.DataFrame(news_rows)
        if hist_path.exists():
            new = pd.concat([pd.read_csv(hist_path), new])
        new.drop_duplicates(["date", "ticker"], keep="last").sort_values(["date", "ticker"]).to_csv(hist_path, index=False)
    print(f"Saved {len(results)} results to {out_dir}" + (f"; {len(failures)} failed: {', '.join(failures)}" if failures else ""))


if __name__ == "__main__":
    main()
