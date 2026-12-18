"""XGBoost models, walk-forward back-testing and the current forecast.

For each horizon (1 week = 5 trading days, 1 month = 20) two models are fitted:

* a classifier that estimates the probability the share is higher after h days;
* a quantile regressor for the 10th, 50th and 90th percentile of the h-day return,
  which gives an expected range rather than a single price target.

The back-test is walk-forward: the model is refitted every `retrain_every` days
using only rows whose outcome was already known on the refit date (an embargo of
h days), then used to predict the next block of days it has never seen.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import brier_score_loss, roc_auc_score

from . import config
from .features import describe


@dataclass
class HorizonForecast:
    label: str
    horizon: int
    prob_up: float
    q_low: float
    q_mid: float
    q_high: float
    base_rate: float
    contributions: pd.DataFrame
    importance: pd.DataFrame
    as_of: pd.Timestamp
    prob_raw: float = float("nan")
    skill_weight: float | None = None
    backtest: pd.DataFrame = field(default_factory=pd.DataFrame)
    metrics: dict = field(default_factory=dict)
    equity: pd.DataFrame = field(default_factory=pd.DataFrame)
    calibration: pd.DataFrame = field(default_factory=pd.DataFrame)


def _classifier() -> xgb.XGBClassifier:
    return xgb.XGBClassifier(objective="binary:logistic", **config.XGB_CLASSIFIER_PARAMS)


def _quantile_model() -> xgb.XGBRegressor:
    return xgb.XGBRegressor(
        objective="reg:quantileerror", quantile_alpha=np.array(config.QUANTILES), **config.XGB_QUANTILE_PARAMS
    )


def _fit(X: pd.DataFrame, y_up: pd.Series, y_ret: pd.Series):
    clf = _classifier().fit(X, y_up.astype(int))
    # Winsorise returns so a few extreme days do not dominate the range model.
    lo, hi = y_ret.quantile([0.005, 0.995])
    qr = _quantile_model().fit(X, y_ret.clip(lo, hi))
    return clf, qr


def _predict_quantiles(qr: xgb.XGBRegressor, X: pd.DataFrame) -> np.ndarray:
    q = np.asarray(qr.predict(X)).reshape(len(X), -1)
    return np.sort(q, axis=1)  # guard against crossing quantiles


def shrink_weight(prob: pd.Series, base: pd.Series, actual: pd.Series) -> float:
    """How much of the model's deviation from the base rate to trust (0 to 1).

    Chooses w to minimise the Brier score of  base + w * (prob - base)  on past
    out-of-sample predictions. A model with no proven skill gets w close to 0, so
    its forecast falls back to the share's historical frequency of rising.
    """
    d = (prob - base).to_numpy(dtype=float)
    denom = float((d * d).sum())
    if len(d) < 120 or denom <= 0:
        return 0.0
    w = float(((actual.to_numpy(dtype=float) - base.to_numpy(dtype=float)) * d).sum() / denom)
    return float(np.clip(w, 0.0, 1.0))


def _labelled(data: pd.DataFrame, h: int) -> pd.DataFrame:
    return data[data[f"fwd_ret_{h}d"].notna()]


# ---------------------------------------------------------------------------
# Walk-forward back-test
# ---------------------------------------------------------------------------

def walk_forward(
    data: pd.DataFrame,
    features: list[str],
    h: int,
    min_train: int = config.MIN_TRAIN_DAYS,
    retrain_every: int = config.RETRAIN_EVERY,
    progress=None,
) -> pd.DataFrame:
    """Out-of-sample predictions for every labelled day after the first `min_train`."""
    lab = _labelled(data, h)
    n = len(lab)
    if n < min_train + retrain_every:
        return pd.DataFrame()
    X, y_up, y_ret = lab[features], lab[f"up_{h}d"], lab[f"fwd_ret_{h}d"]
    starts = list(range(min_train, n, retrain_every))
    rows = []
    for k, s in enumerate(starts):
        train_end = s - h  # embargo: outcomes of these rows were known by day s
        clf, qr = _fit(X.iloc[:train_end], y_up.iloc[:train_end], y_ret.iloc[:train_end])
        block = slice(s, min(s + retrain_every, n))
        Xb = X.iloc[block]
        q = _predict_quantiles(qr, Xb)
        rows.append(
            pd.DataFrame(
                {
                    "prob_up": clf.predict_proba(Xb)[:, 1],
                    "q_low": q[:, 0],
                    "q_mid": q[:, 1],
                    "q_high": q[:, -1],
                    "base_rate": float(y_up.iloc[:train_end].mean()),
                    "actual_ret": y_ret.iloc[block].values,
                    "actual_up": y_up.iloc[block].values,
                },
                index=Xb.index,
            )
        )
        if progress:
            progress((k + 1) / len(starts))
    bt = pd.concat(rows)
    # Skill-adjusted probability, using only earlier predictions whose outcomes were known.
    bt["skill_weight"] = 0.0
    for s in starts[1:]:
        start_date = X.index[s]
        known_until = X.index[s - h]
        past = bt[bt.index < known_until]
        bt.loc[bt.index >= start_date, "skill_weight"] = shrink_weight(past["prob_up"], past["base_rate"], past["actual_up"])
    bt["prob_adj"] = bt["base_rate"] + bt["skill_weight"] * (bt["prob_up"] - bt["base_rate"])
    return bt


def evaluate_backtest(
    bt: pd.DataFrame, h: int, threshold: float = config.SIGNAL_THRESHOLD, cost: float = 0.0005
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Accuracy and calibration metrics, plus an illustrative long/cash equity curve."""
    if bt.empty:
        return {}, pd.DataFrame(), pd.DataFrame()
    y, p = bt["actual_up"].astype(int), bt["prob_adj"]
    raw = bt["prob_up"]
    pred = (raw >= 0.5).astype(int)
    metrics = {
        "Out-of-sample days": len(bt),
        "First prediction": bt.index[0].date().isoformat(),
        "Share of days that rose": float(y.mean()),
        "Accuracy of raw model (P>=50% means up)": float((pred == y).mean()),
        "Accuracy of always saying 'up'": float(max(y.mean(), 1 - y.mean())),
        "ROC AUC (0.5 = no skill)": float(roc_auc_score(y, raw)) if y.nunique() > 1 else float("nan"),
        "Brier score, raw model (lower is better)": float(brier_score_loss(y, raw)),
        "Brier score, skill-adjusted": float(brier_score_loss(y, p)),
        "Brier score of base rate": float(brier_score_loss(y, bt["base_rate"].clip(0, 1))),
        "Range coverage (target 80%)": float(((bt["actual_ret"] >= bt["q_low"]) & (bt["actual_ret"] <= bt["q_high"])).mean()),
        "Average predicted range width": float((bt["q_high"] - bt["q_low"]).mean()),
    }
    sig = p >= threshold
    metrics[f"Days with P(up) >= {threshold:.0%}"] = int(sig.sum())
    metrics[f"Hit rate when P(up) >= {threshold:.0%}"] = float(y[sig].mean()) if sig.any() else float("nan")
    metrics[f"Average {h}-day return when P(up) >= {threshold:.0%}"] = (
        float(bt.loc[sig, "actual_ret"].mean()) if sig.any() else float("nan")
    )
    metrics[f"Average {h}-day return, all days"] = float(bt["actual_ret"].mean())

    # Calibration: when the model said ~60%, did the share rise ~60% of the time?
    bins = [0, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 1.0]
    cal = (
        bt.assign(bucket=pd.cut(p, bins=bins, include_lowest=True))
        .groupby("bucket", observed=True)
        .agg(predicted=("prob_adj", "mean"), observed=("actual_up", "mean"), days=("prob_adj", "size"))
        .reset_index()
    )
    cal["bucket"] = cal["bucket"].astype(str)

    # Non-overlapping h-day periods: hold the share when P(up) >= threshold, else cash.
    step = bt.iloc[::h]
    pos = (step["prob_adj"] >= threshold).astype(float)
    trades = pos.diff().abs().fillna(pos.iloc[0])
    strat = pos * step["actual_ret"] - trades * cost
    equity = pd.DataFrame(
        {"Model long/cash": (1 + strat).cumprod(), "Buy and hold": (1 + step["actual_ret"]).cumprod()}, index=step.index
    )
    years = max(len(step) * h / 252, 1e-9)
    for col in equity:
        curve = equity[col]
        metrics[f"{col}: annualised return"] = float(curve.iloc[-1] ** (1 / years) - 1)
        metrics[f"{col}: max drawdown"] = float((curve / curve.cummax() - 1).min())
    metrics["Model long/cash: time invested"] = float(pos.mean())
    return metrics, equity, cal


# ---------------------------------------------------------------------------
# Current forecast
# ---------------------------------------------------------------------------

def current_forecast(data: pd.DataFrame, features: list[str], label: str, h: int) -> HorizonForecast:
    """Fit on all labelled history and forecast from the latest row."""
    lab = _labelled(data, h)
    if len(lab) < 300:
        raise ValueError(f"Not enough history to model a {label} horizon ({len(lab)} labelled days)")
    clf, qr = _fit(lab[features], lab[f"up_{h}d"], lab[f"fwd_ret_{h}d"])
    latest = data[features].iloc[[-1]]
    prob = float(clf.predict_proba(latest)[0, 1])
    q = _predict_quantiles(qr, latest)[0]

    booster = clf.get_booster()
    contrib = booster.predict(xgb.DMatrix(latest, feature_names=features), pred_contribs=True)[0]
    contributions = pd.DataFrame(
        {"feature": features, "description": [describe(f) for f in features], "value": latest.iloc[0].values, "contribution": contrib[:-1]}
    )
    contributions["abs"] = contributions["contribution"].abs()
    contributions = contributions.sort_values("abs", ascending=False).drop(columns="abs").reset_index(drop=True)

    gain = booster.get_score(importance_type="gain")
    importance = (
        pd.DataFrame({"feature": list(gain), "gain": list(gain.values())})
        .assign(description=lambda d: d["feature"].map(describe))
        .sort_values("gain", ascending=False)
        .reset_index(drop=True)
    )
    if not importance.empty:
        importance["share"] = importance["gain"] / importance["gain"].sum()

    return HorizonForecast(
        label=label,
        horizon=h,
        prob_up=prob,
        prob_raw=prob,
        q_low=float(q[0]),
        q_mid=float(q[1]),
        q_high=float(q[-1]),
        base_rate=float(lab[f"up_{h}d"].mean()),
        contributions=contributions,
        importance=importance,
        as_of=data.index[-1],
    )


def apply_skill_adjustment(fc: HorizonForecast) -> None:
    """Shrink the live forecast toward the base rate by the back-test's proven skill."""
    bt = fc.backtest
    if bt.empty:
        return
    known = bt.iloc[: max(len(bt) - fc.horizon, 0)]
    fc.skill_weight = shrink_weight(known["prob_up"], known["base_rate"], known["actual_up"])
    fc.prob_up = fc.base_rate + fc.skill_weight * (fc.prob_raw - fc.base_rate)


def skill_label(fc: HorizonForecast) -> str:
    if fc.skill_weight is None:
        return "Not back-tested"
    auc = fc.metrics.get("ROC AUC (0.5 = no skill)", float("nan"))
    if fc.skill_weight >= 0.5 and auc >= 0.55:
        return "Some evidence of skill"
    if fc.skill_weight >= 0.2 and auc >= 0.52:
        return "Weak evidence of skill"
    return "No reliable skill shown"


def forecast_sentence(fc: HorizonForecast) -> str:
    trading = f"{fc.horizon} trading days"
    s = (
        f"Based on data up to {fc.as_of:%d %b %Y}, the model estimates a {fc.prob_up:.0%} probability of a "
        f"positive return over the next {trading} ({fc.label}), with an estimated 80% range of "
        f"{fc.q_low:+.1%} to {fc.q_high:+.1%} (middle estimate {fc.q_mid:+.1%})."
    )
    s += f" For comparison, the share rose over {fc.base_rate:.0%} of all past {fc.horizon}-day periods."
    if fc.metrics and fc.skill_weight is not None:
        auc = fc.metrics.get("ROC AUC (0.5 = no skill)")
        cov = fc.metrics.get("Range coverage (target 80%)")
        s += (
            f" In the walk-forward back-test the model's AUC was {auc:.2f} (0.50 is no better than chance)"
            f" and the range contained the actual outcome {cov:.0%} of the time."
        )
        if fc.skill_weight < 0.999:
            s += (
                f" The raw model said {fc.prob_raw:.0%}; it was moderated toward the historical rate because"
                f" the back-test supports trusting only {fc.skill_weight:.0%} of its view ({skill_label(fc).lower()})."
            )
    else:
        s += " This probability has not been checked by a back-test, so treat it with extra caution."
    return s
