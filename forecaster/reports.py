"""CSV and Excel exports."""

from __future__ import annotations

import io

import pandas as pd

from .model import forecast_sentence
from .pipeline import Analysis

DISCLAIMER = (
    "These are statistical estimates from historical data, not predictions or financial advice. "
    "Past relationships may not hold in future and the actual outcome can fall outside any range shown."
)


def summary_table(a: Analysis) -> pd.DataFrame:
    rows = [
        ("Ticker", a.ticker),
        ("Data up to", a.prices.index[-1].date().isoformat()),
        ("Last close (adjusted)", round(float(a.prices["close"].iloc[-1]), 2)),
        ("Trend", a.trend["label"]),
        ("Risk level", a.risk["label"]),
        ("Volatility (60 days, annualised)", a.risk["volatility_60d"]),
        ("Max drawdown (1 year)", a.risk["max_drawdown_1y"]),
        ("Beta to S&P 500 (1 year)", a.risk["beta_1y"]),
    ]
    for label, fc in a.forecasts.items():
        rows += [
            (f"P(up) over {label}", fc.prob_up),
            (f"{label} range low (10th pct)", fc.q_low),
            (f"{label} middle estimate", fc.q_mid),
            (f"{label} range high (90th pct)", fc.q_high),
            (f"{label} summary", forecast_sentence(fc)),
        ]
    rows.append(("Disclaimer", DISCLAIMER))
    return pd.DataFrame(rows, columns=["Item", "Value"])


def backtest_table(a: Analysis) -> pd.DataFrame:
    frames = []
    for label, fc in a.forecasts.items():
        if not fc.backtest.empty:
            frames.append(fc.backtest.assign(horizon=label))
    return pd.concat(frames).reset_index() if frames else pd.DataFrame()


def to_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def to_excel(a: Analysis) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        summary_table(a).to_excel(xw, sheet_name="Summary", index=False)
        for label, fc in a.forecasts.items():
            name = label.replace(" ", "")
            fc.contributions.head(25).to_excel(xw, sheet_name=f"Factors_{name}", index=False)
            if fc.metrics:
                pd.DataFrame(list(fc.metrics.items()), columns=["Metric", "Value"]).to_excel(
                    xw, sheet_name=f"Backtest_{name}", index=False
                )
            if not fc.calibration.empty:
                fc.calibration.to_excel(xw, sheet_name=f"Calibration_{name}", index=False)
        bt = backtest_table(a)
        if not bt.empty:
            bt.to_excel(xw, sheet_name="Backtest_predictions", index=False)
        a.dataset.reset_index().to_excel(xw, sheet_name="Data", index=False)
        for ws in xw.book.worksheets:
            for col in ws.columns:
                width = max(len(str(c.value)) if c.value is not None else 0 for c in col[:200])
                ws.column_dimensions[col[0].column_letter].width = min(max(10, width + 2), 80)
    return buf.getvalue()
