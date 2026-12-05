from __future__ import annotations

import numpy as np
import pandas as pd
from backend.engine.context import EvaluationContext

DEFAULT_MAX_STALE_DAYS = 270


def _get_indicator_slice(ctx: EvaluationContext, country_code: str, indicator: str) -> pd.DataFrame:
    if ctx.macro_panel.empty:
        return pd.DataFrame()
    return ctx.macro_panel[
        (ctx.macro_panel["country_code"] == country_code)
        & (ctx.macro_panel["indicator"] == indicator)
    ]


def get_macro_value(
    ctx: EvaluationContext,
    country_code: str,
    indicator: str,
    offset: int = 0,
    max_stale_days: int = DEFAULT_MAX_STALE_DAYS,
) -> float | None:
    """
    Returns the macro observation where available_date <= rank_dt.
    Rejects dead/stale series if the latest observation exceeds max_stale_days.
    """
    sub = _get_indicator_slice(ctx, country_code, indicator)
    if sub.empty or len(sub) <= offset:
        return None
    latest_row = sub.iloc[-1]
    if (ctx.rank_dt - latest_row["obs_date"]).days > max_stale_days:
        return None
    return float(sub.iloc[-(1 + offset)]["value"])


def resolve_macro_column(
    ctx: EvaluationContext,
    indicator: str,
    offset: int = 0,
    max_stale_days: int = DEFAULT_MAX_STALE_DAYS,
) -> pd.Series:
    res = []
    for _, row in ctx.data.iterrows():
        cc = row.get("country_code")
        if not cc or pd.isna(cc):
            res.append(np.nan)
            continue
        val = get_macro_value(ctx, str(cc), indicator, offset=offset, max_stale_days=max_stale_days)
        res.append(val if val is not None else np.nan)
    return pd.Series(res, index=ctx.data.index, dtype=float)


def resolve_macro_lag(ctx: EvaluationContext, indicator: str) -> pd.Series:
    res = []
    for _, row in ctx.data.iterrows():
        cc = row.get("country_code")
        if not cc or pd.isna(cc):
            res.append(np.nan)
            continue
        sub = _get_indicator_slice(ctx, str(cc), indicator)
        if sub.empty:
            res.append(np.nan)
        else:
            obs_dt = sub.iloc[-1]["obs_date"]
            res.append(float((ctx.rank_dt - obs_dt).days))
    return pd.Series(res, index=ctx.data.index, dtype=float)


def resolve_macro_grading(ctx: EvaluationContext, indicator: str) -> pd.Series:
    res = []
    for _, row in ctx.data.iterrows():
        cc = row.get("country_code")
        if not cc or pd.isna(cc):
            res.append(np.nan)
            continue
        sub = _get_indicator_slice(ctx, str(cc), indicator)
        if sub.empty:
            res.append(np.nan)
        else:
            res.append(float(sub.iloc[-1].get("grading", 2)))
    return pd.Series(res, index=ctx.data.index, dtype=float)


def resolve_macro_zscore(
    ctx: EvaluationContext,
    indicator: str,
    min_obs: int = 12,
    clip: float = 4.0,
    max_stale_days: int = DEFAULT_MAX_STALE_DAYS,
) -> pd.Series:
    res = []
    for _, row in ctx.data.iterrows():
        cc = row.get("country_code")
        if not cc or pd.isna(cc):
            res.append(np.nan)
            continue
        sub = _get_indicator_slice(ctx, str(cc), indicator)
        if sub.empty or len(sub) < min_obs:
            res.append(np.nan)
            continue
        latest_obs_dt = sub.iloc[-1]["obs_date"]
        if (ctx.rank_dt - latest_obs_dt).days > max_stale_days:
            res.append(np.nan)
            continue

        vals = sub["value"].astype(float)
        med = float(vals.median())
        mad = float((vals - med).abs().median())
        scale = 1.4826 * mad
        if scale <= 1e-9:
            scale = float(vals.std(ddof=1))
        if scale <= 1e-9 or pd.isna(scale):
            res.append(0.0)
        else:
            z = (float(vals.iloc[-1]) - med) / scale
            res.append(round(float(np.clip(z, -clip, clip)), 4))
    return pd.Series(res, index=ctx.data.index, dtype=float)


def compute_macro_spreads(ctx: EvaluationContext) -> None:
    base_inds = [
        "Yield10Y",
        "Yield3M",
        "CPI_YoY",
        "GDP_YoY",
        "GDP_QoQ",
        "UnempRate",
        "IndProd_YoY",
        "OECD_CLI",
        "CurrAcct%GDP",
    ]
    for ind in base_inds:
        if ind not in ctx.data.columns:
            ctx.data[ind] = resolve_macro_column(ctx, ind, offset=0)

    if "YieldCurve" not in ctx.data.columns:
        ctx.data["YieldCurve"] = ctx.data["Yield10Y"] - ctx.data["Yield3M"]
    if "RealYield10Y" not in ctx.data.columns:
        ctx.data["RealYield10Y"] = ctx.data["Yield10Y"] - ctx.data["CPI_YoY"]
    if "SpreadToUS10Y" not in ctx.data.columns:
        us_10y = get_macro_value(ctx, "USA", "Yield10Y", offset=0)
        ctx.data["SpreadToUS10Y"] = (
            (ctx.data["Yield10Y"] - us_10y)
            if us_10y is not None
            else pd.Series(np.nan, index=ctx.data.index, dtype=float)
        )