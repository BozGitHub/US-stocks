"""Turn SEC EDGAR XBRL company facts into point-in-time fundamentals.

Each figure is dated by when it was first filed with the SEC, not by the period
it describes, so a back-test never uses accounts before they were public.
Later restatements are ignored for the same reason: the first-reported value
is what investors could see at the time.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

REVENUE_TAGS = [
    "RevenueFromContractWithCustomerExcludingAssessedTax",
    "Revenues",
    "SalesRevenueNet",
    "RevenueFromContractWithCustomerIncludingAssessedTax",
    "RevenuesNetOfInterestExpense",
]
NET_INCOME_TAGS = ["NetIncomeLoss", "ProfitLoss"]
EPS_TAGS = ["EarningsPerShareDiluted", "EarningsPerShareBasic"]
EQUITY_TAGS = ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"]
LIABILITY_TAGS = ["Liabilities"]
ASSET_TAGS = ["Assets"]


def _entries(facts: dict, tags: list[str], unit_prefix: str) -> list[tuple[int, dict]]:
    """All reported values for the given tags; the tag's position is its priority."""
    gaap = facts.get("facts", {}).get("us-gaap", {})
    rows = []
    for priority, tag in enumerate(tags):
        units = gaap.get(tag, {}).get("units", {})
        for unit, items in units.items():
            if unit.startswith(unit_prefix):
                rows.extend((priority, item) for item in items)
    return rows


def _frame(rows: list[tuple[int, dict]]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["start", "end", "val", "filed", "priority"])
    df = pd.DataFrame(
        {
            "start": [r.get("start") for _, r in rows],
            "end": [r.get("end") for _, r in rows],
            "val": [r.get("val") for _, r in rows],
            "filed": [r.get("filed") for _, r in rows],
            "form": [r.get("form", "") for _, r in rows],
            "priority": [p for p, _ in rows],
        }
    )
    df = df[df["form"].str.startswith(("10-K", "10-Q", "20-F", "40-F"), na=False)]
    for col in ("start", "end", "filed"):
        df[col] = pd.to_datetime(df[col], errors="coerce")
    return df.dropna(subset=["end", "val", "filed"])


def quarterly_flow(facts: dict, tags: list[str], unit_prefix: str = "USD") -> pd.DataFrame:
    """Quarterly values of a flow item (revenue, profit, EPS).

    Returns columns: end, val, available. Fourth quarters, which companies rarely
    report on their own, are derived as full year minus the first three quarters.
    """
    df = _frame(_entries(facts, tags, unit_prefix))
    df = df.dropna(subset=["start"])
    if df.empty:
        return pd.DataFrame(columns=["end", "val", "available"])
    df["days"] = (df["end"] - df["start"]).dt.days
    # First-reported value of each period; between tags, the preferred tag wins.
    df = df.sort_values(["filed", "priority"])
    first = df.groupby(["start", "end"], as_index=False).first()
    # If two tags both describe the same period, keep the preferred one.
    first = first.sort_values(["priority", "filed"]).drop_duplicates(["end", "days"]).sort_values("end")

    q = first[(first["days"] >= 80) & (first["days"] <= 100)][["start", "end", "val", "filed"]].copy()
    annual = first[(first["days"] >= 350) & (first["days"] <= 380)]

    derived = []
    for _, a in annual.iterrows():
        inside = q[(q["start"] >= a["start"] - pd.Timedelta(days=7)) & (q["end"] <= a["end"] + pd.Timedelta(days=7))]
        has_q4 = (inside["end"] - a["end"]).abs().min() <= pd.Timedelta(days=7) if len(inside) else False
        if has_q4:
            continue
        if len(inside) == 3:
            derived.append(
                {
                    "start": inside["end"].max() + pd.Timedelta(days=1),
                    "end": a["end"],
                    "val": a["val"] - inside["val"].sum(),
                    "filed": a["filed"],
                }
            )
    if derived:
        q = pd.concat([q, pd.DataFrame(derived)], ignore_index=True)
    q = q.sort_values("end").drop_duplicates("end", keep="first")
    return q.rename(columns={"filed": "available"})[["end", "val", "available"]].reset_index(drop=True)


def instant_values(facts: dict, tags: list[str], unit_prefix: str = "USD") -> pd.DataFrame:
    """Balance-sheet items (point-in-time values): end, val, available."""
    df = _frame(_entries(facts, tags, unit_prefix))
    df = df[df["start"].isna()] if "start" in df else df
    if df.empty:
        return pd.DataFrame(columns=["end", "val", "available"])
    df = df.sort_values(["filed", "priority"])
    first = df.groupby("end", as_index=False).first().sort_values("end")
    return first.rename(columns={"filed": "available"})[["end", "val", "available"]].reset_index(drop=True)


def _ttm(q: pd.DataFrame) -> pd.DataFrame:
    """Trailing four-quarter sums, only where the four quarters are consecutive."""
    if len(q) < 4:
        return pd.DataFrame(columns=["end", "ttm", "available"])
    q = q.sort_values("end").reset_index(drop=True)
    out = []
    for i in range(3, len(q)):
        window = q.iloc[i - 3 : i + 1]
        span = (window["end"].iloc[-1] - window["end"].iloc[0]).days
        if 250 <= span <= 300:
            out.append({"end": q.loc[i, "end"], "ttm": window["val"].sum(), "available": window["available"].max()})
    return pd.DataFrame(out, columns=["end", "ttm", "available"])


def _yoy(q: pd.DataFrame) -> pd.DataFrame:
    """Growth of each quarter on the same quarter a year earlier."""
    q = q.sort_values("end").reset_index(drop=True)
    out = []
    for i, row in q.iterrows():
        prior = q[(row["end"] - q["end"]).dt.days.between(350, 380)]
        if prior.empty:
            continue
        base = prior["val"].iloc[-1]
        if base and base > 0:
            out.append(
                {"end": row["end"], "yoy": row["val"] / base - 1, "available": max(row["available"], prior["available"].iloc[-1])}
            )
    return pd.DataFrame(out, columns=["end", "yoy", "available"])


def _asof(dates: pd.DatetimeIndex, table: pd.DataFrame, col: str) -> pd.Series:
    """Latest value of `col` that was public on each date."""
    if table.empty:
        return pd.Series(np.nan, index=dates, name=col)
    t = table.dropna(subset=[col]).sort_values(["available", "end"]).drop_duplicates("available", keep="last")
    left = pd.DataFrame({"date": dates})
    merged = pd.merge_asof(left, t[["available", col]], left_on="date", right_on="available", direction="backward")
    return pd.Series(merged[col].values, index=dates, name=col)


def fundamental_features(facts: dict, dates: pd.DatetimeIndex, close: pd.Series) -> pd.DataFrame:
    """Daily, point-in-time fundamental ratios aligned to `dates`."""
    rev = quarterly_flow(facts, REVENUE_TAGS)
    ni = quarterly_flow(facts, NET_INCOME_TAGS)
    eps = quarterly_flow(facts, EPS_TAGS, unit_prefix="USD/shares")
    equity = instant_values(facts, EQUITY_TAGS)
    liabilities = instant_values(facts, LIABILITY_TAGS)
    assets = instant_values(facts, ASSET_TAGS)

    out = pd.DataFrame(index=dates)

    rev_ttm, ni_ttm, eps_ttm = _ttm(rev), _ttm(ni), _ttm(eps)
    out["revenue_growth_yoy"] = _asof(dates, _yoy(rev), "yoy")
    out["eps_growth_yoy"] = _asof(dates, _yoy(eps), "yoy")

    if not rev_ttm.empty and not ni_ttm.empty:
        margin = rev_ttm.merge(ni_ttm, on="end", suffixes=("_rev", "_ni"))
        margin["net_margin"] = margin["ttm_ni"] / margin["ttm_rev"].replace(0, np.nan)
        margin["available"] = margin[["available_rev", "available_ni"]].max(axis=1)
        out["net_margin"] = _asof(dates, margin, "net_margin")
    else:
        out["net_margin"] = np.nan

    eps_now = _asof(dates, eps_ttm, "ttm")
    px = close.reindex(dates)
    out["earnings_yield"] = eps_now / px
    out["pe_ratio"] = (px / eps_now).where(eps_now > 0)

    if not equity.empty and not liabilities.empty:
        bs = equity.merge(liabilities, on="end", suffixes=("_eq", "_li"))
        bs["debt_to_equity"] = bs["val_li"] / bs["val_eq"].where(bs["val_eq"] > 0)
        bs["available"] = bs[["available_eq", "available_li"]].max(axis=1)
        out["liabilities_to_equity"] = _asof(dates, bs, "debt_to_equity")
    else:
        out["liabilities_to_equity"] = np.nan

    if not ni_ttm.empty and not assets.empty:
        roa = ni_ttm.merge(assets.rename(columns={"available": "available_a"}), on="end")
        roa["roa"] = roa["ttm"] / roa["val"].replace(0, np.nan)
        roa["available"] = roa[["available", "available_a"]].max(axis=1)
        out["return_on_assets"] = _asof(dates, roa, "roa")
    else:
        out["return_on_assets"] = np.nan

    filed = pd.concat([rev["available"], ni["available"], eps["available"]]).dropna()
    last_filed = np.sort(pd.DatetimeIndex(filed).unique().values.astype("datetime64[ns]"))
    if len(last_filed):
        d = dates.values.astype("datetime64[ns]")
        idx = np.searchsorted(last_filed, d, side="right") - 1
        days = (d - last_filed[np.clip(idx, 0, None)]) / np.timedelta64(1, "D")
        days[idx < 0] = np.nan
        out["days_since_report"] = days
    else:
        out["days_since_report"] = np.nan
    return out


def latest_snapshot(facts: dict) -> dict:
    """Headline figures for display (most recent first-reported values)."""
    rev_ttm = _ttm(quarterly_flow(facts, REVENUE_TAGS))
    ni_ttm = _ttm(quarterly_flow(facts, NET_INCOME_TAGS))
    eps_ttm = _ttm(quarterly_flow(facts, EPS_TAGS, unit_prefix="USD/shares"))
    snap = {"name": facts.get("entityName", "")}
    if not rev_ttm.empty:
        snap["revenue_ttm"] = float(rev_ttm["ttm"].iloc[-1])
        snap["revenue_period_end"] = rev_ttm["end"].iloc[-1].date().isoformat()
    if not ni_ttm.empty:
        snap["net_income_ttm"] = float(ni_ttm["ttm"].iloc[-1])
    if not eps_ttm.empty:
        snap["eps_ttm"] = float(eps_ttm["ttm"].iloc[-1])
    return snap
