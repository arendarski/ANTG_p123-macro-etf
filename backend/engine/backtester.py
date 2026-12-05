from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any
import numpy as np
import pandas as pd

from backend.db.repository import DataRepository
from backend.engine.context import PreloadedData
from backend.engine.screener import ScreenConfig, run_screen


FREQ_DAYS_MAP = {
    "1D": 1,
    "1W": 7,
    "2W": 14,
    "3W": 21,
    "4W": 28,
    "6W": 42,
    "8W": 56,
    "13W": 91,
    "26W": 182,
    "52W": 364,
}


@dataclass
class BacktestConfig:
    screen: ScreenConfig
    start_date: date
    end_date: date
    rebalance_freq: str = "4W"
    slippage_pct: float = 0.25
    price_mode: str = "hl2c"
    long_weight_pct: float = 100.0
    max_pos_pct: float = 0.0
    rank_tolerance: float = 0.0
    carry_cost_pct: float = 1.5
    risk_period: str = "monthly"


@dataclass
class BacktestResult:
    statistics: dict[str, dict[str, float | None]]
    chart_series: list[dict[str, Any]]
    periods: list[dict[str, Any]]
    factor_columns: list[str]


def _exec_price(row: pd.Series, mode: str) -> float:
    if mode == "next_open":
        return float(row["adj_open"])
    if mode == "next_close":
        return float(row["adj_close"])
    if mode == "hl_avg":
        return float((row["adj_high"] + row["adj_low"]) / 2.0)
    return float((row["adj_high"] + row["adj_low"] + 2.0 * row["adj_close"]) / 4.0)


def _lookup_price_on_or_before(
    price_lookup: pd.DataFrame,
    prices_df: pd.DataFrame,
    ticker: str,
    target_dt: date,
    min_dt: date,
    mode: str,
) -> float | None:
    if (ticker, target_dt) in price_lookup.index:
        return _exec_price(price_lookup.loc[(ticker, target_dt)], mode)
    sub = prices_df[
        (prices_df["ticker"] == ticker)
        & (prices_df["date"] >= min_dt)
        & (prices_df["date"] <= target_dt)
    ].sort_values("date")
    if sub.empty:
        return None
    return _exec_price(sub.iloc[-1], mode)


def _compute_risk_stats(
    screen_nav: pd.Series,
    bench_nav: pd.Series,
    risk_period: str = "monthly",
) -> dict[str, dict[str, float | None]]:
    def _max_dd(nav: pd.Series) -> float:
        if nav.empty:
            return 0.0
        peak = nav.cummax()
        dd = ((nav / peak) - 1.0) * 100.0
        return float(dd.min())

    total_days = (screen_nav.index[-1] - screen_nav.index[0]).days if len(screen_nav) > 1 else 0
    years = total_days / 365.25 if total_days > 0 else 0.0

    s_tot = float((screen_nav.iloc[-1] / screen_nav.iloc[0] - 1.0) * 100.0) if len(screen_nav) > 1 else 0.0
    b_tot = float((bench_nav.iloc[-1] / bench_nav.iloc[0] - 1.0) * 100.0) if len(bench_nav) > 1 else 0.0

    s_cagr = float(((screen_nav.iloc[-1] / screen_nav.iloc[0]) ** (1.0 / years) - 1.0) * 100.0) if years > 0 else s_tot
    b_cagr = float(((bench_nav.iloc[-1] / bench_nav.iloc[0]) ** (1.0 / years) - 1.0) * 100.0) if years > 0 else b_tot

    rule_map = {"daily": "D", "weekly": "W-FRI", "monthly": "ME"}
    ann_factor_map = {"daily": 252.0, "weekly": 52.0, "monthly": 12.0}
    resample_rule = rule_map.get(risk_period, "ME")
    ann = ann_factor_map.get(risk_period, 12.0)

    if risk_period == "daily":
        s_ret = screen_nav.pct_change().dropna()
        b_ret = bench_nav.pct_change().dropna()
    else:
        s_ret = screen_nav.resample(resample_rule).last().pct_change().dropna()
        b_ret = bench_nav.resample(resample_rule).last().pct_change().dropna()

    aligned = pd.concat([s_ret.rename("s"), b_ret.rename("b")], axis=1).dropna()

    def _single_stats(r: pd.Series) -> dict[str, float | None]:
        if len(r) < 2:
            return {"sharpe": None, "sortino": None, "stddev": None}
        mean_r = float(r.mean())
        std_r = float(r.std(ddof=1))
        # Target downside deviation across ALL observations N (not just negative periods)
        down_std = float(np.sqrt((np.minimum(r, 0.0) ** 2).mean()))

        sharpe = (mean_r / std_r) * np.sqrt(ann) if std_r > 1e-12 else 0.0
        sortino = (mean_r / down_std) * np.sqrt(ann) if down_std > 1e-12 else None
        stddev_ann = std_r * np.sqrt(ann) * 100.0
        return {
            "sharpe": round(sharpe, 2),
            "sortino": round(sortino, 2) if sortino is not None else None,
            "stddev": round(stddev_ann, 2),
        }

    s_stats = _single_stats(aligned["s"] if not aligned.empty else s_ret)
    b_stats = _single_stats(aligned["b"] if not aligned.empty else b_ret)

    correl = r2 = beta = alpha = None
    if len(aligned) >= 3:
        std_s = float(aligned["s"].std(ddof=1))
        var_b = float(aligned["b"].var(ddof=1))
        if var_b > 1e-12 and std_s > 1e-12:
            cov = float(aligned["s"].cov(aligned["b"]))
            correl = float(aligned["s"].corr(aligned["b"]))
            r2 = correl ** 2
            beta = cov / var_b
            alpha = (float(aligned["s"].mean()) - beta * float(aligned["b"].mean())) * ann * 100.0

    return {
        "screen": {
            "total_return": round(s_tot, 2),
            "annualized_return": round(s_cagr, 2),
            "max_drawdown": round(_max_dd(screen_nav), 2),
            **s_stats,
            "correl_bench": round(correl, 2) if correl is not None else None,
            "r_squared": round(r2, 2) if r2 is not None else None,
            "beta": round(beta, 2) if beta is not None else None,
            "alpha": round(alpha, 2) if alpha is not None else None,
        },
        "benchmark": {
            "total_return": round(b_tot, 2),
            "annualized_return": round(b_cagr, 2),
            "max_drawdown": round(_max_dd(bench_nav), 2),
            **b_stats,
            "correl_bench": None,
            "r_squared": None,
            "beta": None,
            "alpha": None,
        },
    }


def run_backtest(repo: DataRepository, cfg: BacktestConfig) -> BacktestResult:
    """Executes full Portfolio123-style Equal-Weight Screen Backtest."""
    scfg = cfg.screen

    memberships = repo.load_universe_memberships(scfg.universe_id)
    all_tickers = list(dict.fromkeys([*memberships["ticker"].unique().tolist(), scfg.benchmark, "SPY"]))
    instruments = repo.load_instruments(all_tickers)
    prices = repo.load_prices(all_tickers, cfg.start_date - timedelta(days=900), cfg.end_date)

    countries = instruments["country_code"].dropna().unique().tolist()
    if "USA" not in countries:
        countries.append("USA")
    macro = repo.load_macro_pit(countries, cfg.end_date)

    ranking_system_spec = None
    if scfg.ranking.mode == "ranking_system":
        if not scfg.ranking.ranking_system_id:
            raise ValueError("Ranking mode 'ranking_system' requires ranking_system_id")
        rs_record = repo.get_ranking_system(scfg.ranking.ranking_system_id)
        if not rs_record:
            raise ValueError(f"Ranking system '{scfg.ranking.ranking_system_id}' not found")
        ranking_system_spec = rs_record["spec"]

    preloaded = PreloadedData(
        memberships_df=memberships,
        instruments_df=instruments,
        prices_panel=prices,
        macro_panel=macro,
        ranking_system_spec=ranking_system_spec,
    )

    bench_prices = prices[
        (prices["ticker"] == scfg.benchmark)
        & (prices["date"] >= cfg.start_date)
        & (prices["date"] <= cfg.end_date)
    ].sort_values("date")
    if bench_prices.empty:
        raise ValueError(
            f"No benchmark price history found for {scfg.benchmark} between {cfg.start_date} and {cfg.end_date}"
        )

    trading_days: list[date] = bench_prices["date"].tolist()
    all_price_days: list[date] = sorted(prices["date"].unique().tolist())
    price_lookup = prices.set_index(["ticker", "date"])

    step_days = FREQ_DAYS_MAP.get(cfg.rebalance_freq, 28)
    as_of_schedule: list[date] = []
    cur = cfg.start_date
    while cur < cfg.end_date:
        as_of_schedule.append(cur)
        if cfg.rebalance_freq == "1D":
            next_tds = [d for d in trading_days if d > cur]
            if not next_tds:
                break
            cur = next_tds[0]
        else:
            cur = cur + timedelta(days=step_days)

    nav_screen = 100.0
    nav_bench = 100.0
    prev_weights: dict[str, float] = {}

    daily_nav_s: dict[date, float] = {}
    daily_nav_b: dict[date, float] = {}
    chart_series: list[dict[str, Any]] = []
    period_logs: list[dict[str, Any]] = []
    factor_columns_seen: list[str] = []

    for idx, as_of_dt in enumerate(as_of_schedule):
        rank_candidates = [d for d in all_price_days if d <= as_of_dt]
        if not rank_candidates:
            continue
        rank_dt = rank_candidates[-1]

        tran_candidates = [d for d in trading_days if d > as_of_dt]
        if not tran_candidates:
            break
        tran_dt = tran_candidates[0]

        if idx + 1 < len(as_of_schedule):
            next_as_of = as_of_schedule[idx + 1]
            next_trans = [d for d in trading_days if d > next_as_of]
            end_dt = next_trans[0] if next_trans else trading_days[-1]
        else:
            end_dt = trading_days[-1]

        if end_dt <= tran_dt:
            continue

        if not daily_nav_s:
            daily_nav_s[tran_dt] = 100.0
            daily_nav_b[tran_dt] = 100.0

        res = run_screen(repo, scfg, rank_dt, preloaded=preloaded)
        for col in res.columns:
            if col not in factor_columns_seen:
                factor_columns_seen.append(col)

        # Rank Tolerance: keep incumbents passing rules within tolerance, sorted by current Rank
        target_tickers = res.rows["ticker"].tolist()
        if cfg.rank_tolerance > 0 and prev_weights and scfg.max_stocks > 0 and not res.rows.empty:
            cutoff_rank = float(res.rows["Rank"].min())
            passing_tol = res.passing_untruncated[
                res.passing_untruncated["Rank"] >= (cutoff_rank - cfg.rank_tolerance)
            ]
            kept_df = passing_tol[passing_tol["ticker"].isin(prev_weights.keys())].sort_values(
                by=["Rank", "ticker"], ascending=[False, True]
            )
            kept = kept_df["ticker"].tolist()
            merged = list(dict.fromkeys([*kept, *target_tickers]))
            target_tickers = merged[: scfg.max_stocks]

        # Validate tradeable execution bar on tran_dt BEFORE allocating weights & slippage
        tradable_tickers = [t for t in target_tickers if (t, tran_dt) in price_lookup.index]

        n_pos = len(tradable_tickers)
        if n_pos > 0:
            raw_w = (cfg.long_weight_pct / 100.0) / n_pos
            if cfg.max_pos_pct > 0:
                raw_w = min(raw_w, cfg.max_pos_pct / 100.0)
            new_weights = {t: raw_w for t in tradable_tickers}
        else:
            new_weights = {}

        cash_pct = max(0.0, 1.0 - sum(new_weights.values()))

        # P123 spec: Slippage applies only when a position enters or exits
        prev_set = set(prev_weights.keys())
        new_set = set(new_weights.keys())
        entered = new_set - prev_set
        exited = prev_set - new_set

        bought_w = sum(new_weights[t] for t in entered)
        sold_w = sum(prev_weights[t] for t in exited)
        turn_pct = max(bought_w, sold_w) * 100.0
        cost_usd = nav_screen * (bought_w + sold_w) * (cfg.slippage_pct / 100.0)

        holdings_detail: list[dict[str, Any]] = []
        gross_ret = 0.0
        stock_rets: list[float] = []

        rows_by_ticker = res.all_ranked.set_index("ticker") if not res.all_ranked.empty else pd.DataFrame()

        for t in tradable_tickers:
            p_start = _exec_price(price_lookup.loc[(t, tran_dt)], cfg.price_mode)
            p_end = _lookup_price_on_or_before(price_lookup, prices, t, end_dt, tran_dt, cfg.price_mode)
            if p_end is None or p_start <= 0:
                p_end = p_start
            pct_t = ((p_end / p_start) - 1.0) * 100.0 if p_start > 0 else 0.0
            stock_rets.append(pct_t)
            gross_ret += new_weights[t] * (pct_t / 100.0)

            meta_row = rows_by_ticker.loc[t].to_dict() if t in rows_by_ticker.index else {}
            holdings_detail.append({
                "ticker": t,
                "name": meta_row.get("name", ""),
                "country_code": meta_row.get("country_code", ""),
                "region": meta_row.get("region", ""),
                "start_price": round(p_start, 2),
                "end_price": round(p_end, 2),
                "pct": round(pct_t, 2),
                "rank": round(float(meta_row.get("Rank", 0.0)), 2),
                "factors": {
                    col: (None if pd.isna(meta_row.get(col)) else round(float(meta_row.get(col)), 2))
                    for col in res.columns
                    if col not in ("ticker", "name", "country_code", "region", "Last", "Rank")
                },
            })

        period_days = (end_dt - tran_dt).days
        leverage = max(0.0, sum(new_weights.values()) - 1.0)
        carry_usd = nav_screen * leverage * (cfg.carry_cost_pct / 100.0) * (period_days / 365.25)

        nav_after_costs = nav_screen - cost_usd - carry_usd
        new_nav_screen = nav_after_costs * (1.0 + gross_ret)
        net_period_ret_pct = ((new_nav_screen / nav_screen) - 1.0) * 100.0

        b_start = float(price_lookup.loc[(scfg.benchmark, tran_dt), "adj_close"])
        b_end = float(price_lookup.loc[(scfg.benchmark, end_dt), "adj_close"])
        bench_ret_pct = ((b_end / b_start) - 1.0) * 100.0 if b_start > 0 else 0.0
        new_nav_bench = nav_bench * (1.0 + bench_ret_pct / 100.0)

        sub_days = [d for d in trading_days if tran_dt < d < end_dt]
        for d in sub_days:
            d_gross = 0.0
            for t in tradable_tickers:
                if (t, d) in price_lookup.index:
                    ps = _exec_price(price_lookup.loc[(t, tran_dt)], cfg.price_mode)
                    pd_val = float(price_lookup.loc[(t, d), "adj_close"])
                    if ps > 0:
                        d_gross += new_weights[t] * ((pd_val / ps) - 1.0)
            daily_nav_s[d] = nav_after_costs * (1.0 + d_gross)
            bd = float(price_lookup.loc[(scfg.benchmark, d), "adj_close"])
            daily_nav_b[d] = nav_bench * (bd / b_start) if b_start > 0 else nav_bench

        daily_nav_s[end_dt] = new_nav_screen
        daily_nav_b[end_dt] = new_nav_bench

        nav_screen = new_nav_screen
        nav_bench = new_nav_bench
        prev_weights = new_weights

        period_logs.append({
            "period_num": len(period_logs) + 1,
            "as_of_dt": as_of_dt.isoformat(),
            "rank_dt": rank_dt.isoformat(),
            "tran_dt": tran_dt.isoformat(),
            "end_dt": end_dt.isoformat(),
            "num_pos": n_pos,
            "new_pos": len(entered),
            "sold_pos": len(exited),
            "turn_pct": round(turn_pct, 1),
            "ret_pct": round(net_period_ret_pct, 2),
            "bench_pct": round(bench_ret_pct, 2),
            "excess_pct": round(net_period_ret_pct - bench_ret_pct, 2),
            "nav_screen": round(nav_screen, 2),
            "nav_bench": round(nav_bench, 2),
            "costs": round(cost_usd + carry_usd, 2),
            "cash_pct": round(cash_pct * 100.0, 1),
            "min_pct_no_slip": round(min(stock_rets), 2) if stock_rets else 0.0,
            "max_pct_no_slip": round(max(stock_rets), 2) if stock_rets else 0.0,
            "stddev_cs": round(float(np.std(stock_rets, ddof=1)), 2) if len(stock_rets) > 1 else 0.0,
            "holdings": holdings_detail,
        })

        chart_series.append({
            "date": end_dt.isoformat(),
            "screen_ret_pct": round(nav_screen - 100.0, 2),
            "bench_ret_pct": round(nav_bench - 100.0, 2),
            "turnover_pct": round(turn_pct, 1),
            "num_pos": n_pos,
        })

    s_nav_series = pd.Series(daily_nav_s)
    s_nav_series.index = pd.to_datetime(s_nav_series.index)
    s_nav_series = s_nav_series.sort_index()

    b_nav_series = pd.Series(daily_nav_b)
    b_nav_series.index = pd.to_datetime(b_nav_series.index)
    b_nav_series = b_nav_series.sort_index()

    statistics = _compute_risk_stats(s_nav_series, b_nav_series, risk_period=cfg.risk_period)

    return BacktestResult(
        statistics=statistics,
        chart_series=chart_series,
        periods=list(reversed(period_logs)),
        factor_columns=factor_columns_seen,
    )