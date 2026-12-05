from __future__ import annotations

import numpy as np
import pandas as pd
from backend.engine.context import EvaluationContext


def _get_ticker_prices(ctx: EvaluationContext, ticker: str) -> pd.DataFrame:
    if ctx.prices_panel.empty:
        return pd.DataFrame()
    return ctx.prices_panel[ctx.prices_panel["ticker"] == ticker].sort_values("date")


def compute_close(ctx: EvaluationContext, bars: int = 0) -> pd.Series:
    """
    Point-in-time close price `bars` ago (dividend & split adjusted per P123 spec,
    scaled to current unadjusted bar 0 Price).
    """
    if bars == 0:
        return ctx.data["Price"]

    res = []
    for ticker in ctx.data["ticker"]:
        tp = _get_ticker_prices(ctx, ticker)
        if len(tp) <= bars:
            res.append(np.nan)
            continue
        p0_raw = float(tp["close"].iloc[-1])
        p0_adj = float(tp["adj_close"].iloc[-1])
        pb_adj = float(tp["adj_close"].iloc[-(1 + bars)])
        if p0_adj <= 0:
            res.append(np.nan)
            continue
        res.append(round(p0_raw * (pb_adj / p0_adj), 4))
    return pd.Series(res, index=ctx.data.index, dtype=float)


def compute_sma(ctx: EvaluationContext, bars: int, offset: int = 0) -> pd.Series:
    """Simple Moving Average on current Price scale (dividend & split adjusted)."""
    res = []
    for ticker in ctx.data["ticker"]:
        tp = _get_ticker_prices(ctx, ticker)
        if len(tp) < bars + offset:
            res.append(np.nan)
            continue
        p0_raw = float(tp["close"].iloc[-1])
        p0_adj = float(tp["adj_close"].iloc[-1])
        if p0_adj <= 0:
            res.append(np.nan)
            continue
        series = tp["adj_close"].iloc[: len(tp) - offset] if offset > 0 else tp["adj_close"]
        sma_adj = float(series.tail(bars).mean())
        res.append(round(p0_raw * (sma_adj / p0_adj), 4))
    return pd.Series(res, index=ctx.data.index, dtype=float)


def compute_rsi(ctx: EvaluationContext, bars: int = 14, offset: int = 0) -> pd.Series:
    """Welles Wilder's Relative Strength Index."""
    res = []
    for ticker in ctx.data["ticker"]:
        tp = _get_ticker_prices(ctx, ticker)
        if len(tp) < bars + offset + 1:
            res.append(np.nan)
            continue
        closes = tp["adj_close"].iloc[: len(tp) - offset] if offset > 0 else tp["adj_close"]
        delta = closes.diff().dropna()
        gains = delta.clip(lower=0.0)
        losses = -delta.clip(upper=0.0)

        avg_gain = float(gains.ewm(com=bars - 1, min_periods=bars).mean().iloc[-1])
        avg_loss = float(losses.ewm(com=bars - 1, min_periods=bars).mean().iloc[-1])

        if avg_loss == 0:
            res.append(100.0 if avg_gain > 0 else 50.0)
        else:
            rs = avg_gain / avg_loss
            res.append(round(100.0 - (100.0 / (1.0 + rs)), 4))
    return pd.Series(res, index=ctx.data.index, dtype=float)


def compute_return_pct(ctx: EvaluationContext, bars: int, offset: int = 0) -> pd.Series:
    """Total return % (including dividends) over `bars` trading days."""
    res = []
    for ticker in ctx.data["ticker"]:
        tp = _get_ticker_prices(ctx, ticker)
        if len(tp) < bars + offset + 1:
            res.append(np.nan)
            continue
        p_end = float(tp["adj_close"].iloc[-(1 + offset)])
        p_start = float(tp["adj_close"].iloc[-(1 + offset + bars)])
        if p_start == 0:
            res.append(np.nan)
            continue
        ret = ((p_end - p_start) / abs(p_start)) * 100.0
        res.append(round(ret, 4))
    return pd.Series(res, index=ctx.data.index, dtype=float)


def compute_avg_daily_tot(ctx: EvaluationContext, bars: int = 20) -> pd.Series:
    """Average daily dollar volume traded: avg(close * volume)."""
    res = []
    for ticker in ctx.data["ticker"]:
        tp = _get_ticker_prices(ctx, ticker).tail(bars)
        if len(tp) < bars:
            res.append(np.nan)
            continue
        dollar_vol = float((tp["close"] * tp["volume"]).mean())
        res.append(round(dollar_vol, 2))
    return pd.Series(res, index=ctx.data.index, dtype=float)


def compute_dividend_yield(ctx: EvaluationContext) -> pd.Series:
    """Trailing 12-Month distribution yield (100 * sum(div_cash) / Price)."""
    res = []
    for ticker in ctx.data["ticker"]:
        tp = _get_ticker_prices(ctx, ticker).tail(252)
        if tp.empty:
            res.append(np.nan)
            continue
        last_price = float(tp["close"].iloc[-1])
        if last_price <= 0:
            res.append(np.nan)
            continue
        div_sum = float(tp["div_cash"].sum())
        res.append(round((div_sum / last_price) * 100.0, 4))
    return pd.Series(res, index=ctx.data.index, dtype=float)