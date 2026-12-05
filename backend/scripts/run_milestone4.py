from __future__ import annotations

from datetime import date
import pandas as pd

from backend.db.repository import DuckDBRepository
from backend.engine.screener import RankingSpec, RuleItem, ScreenConfig, run_screen
from backend.engine.backtester import BacktestConfig, run_backtest


def main() -> None:
    repo = DuckDBRepository()

    # 1. Full 20-ETF Diagnostic Screen (No filtering rules, inspect values on 2026-11-25)
    diag_cfg = ScreenConfig(
        universe_id="COUNTRY_ETFS_ALL",
        benchmark="ACWI",
        max_stocks=0,
        rules=[
            RuleItem("ShowVar(@SMA200, SMA(200))", enabled=True),
            RuleItem("ShowVar(@RealY10, RealYield10Y)", enabled=True),
            RuleItem("ShowVar(@Curve, YieldCurve)", enabled=True),
        ],
        ranking=RankingSpec(mode="quick", formula="RealYield10Y", sort_dir="DESC"),
    )
    diag = run_screen(repo, diag_cfg, as_of=date(2026, 11, 25))
    print(f"\n=== 1. FULL 20-ETF DIAGNOSTIC SNAPSHOT (Rank Dt: {diag.rank_dt}) ===")
    cols = ["ticker", "country_code", "Last", "Rank", "@SMA200", "@RealY10", "@Curve"]
    print(diag.rows[cols].to_string(index=False))

    # 2. 5-Year Macro + Trend Backtest
    bt_screen = ScreenConfig(
        universe_id="COUNTRY_ETFS_ALL",
        benchmark="ACWI",
        max_stocks=5,
        rules=[
            RuleItem("Close(0) > SMA(200)", enabled=True),
            RuleItem("RealYield10Y > -1.0", enabled=True),
        ],
        ranking=RankingSpec(mode="quick", formula="RealYield10Y", sort_dir="DESC"),
    )
    bt_cfg = BacktestConfig(
        screen=bt_screen,
        start_date=date(2021, 11, 26),
        end_date=date(2026, 11, 25),
        rebalance_freq="4W",
        slippage_pct=0.25,
        price_mode="hl2c",
    )

    print("\n=== 2. RUNNING 5-YEAR COUNTRY ETF MACRO BACKTEST (2021-11-26 to 2026-11-25) ===")
    bt = run_backtest(repo, bt_cfg)

    stats_df = pd.DataFrame(bt.statistics).T
    print("\n--- Risk & Return Statistics (Monthly Period) ---")
    print(stats_df.to_string())

    log_df = pd.DataFrame([
        {k: v for k, v in p.items() if k != "holdings"}
        for p in bt.periods[:10]
    ])
    print("\n--- Latest 10 Rebalance Periods (Matches Image 3 Table) ---")
    print(log_df.to_string(index=False))

    latest_p = bt.periods[0]
    print(
        f"\n--- Drill-Down Modal for Period #{latest_p['period_num']} "
        f"(Rank Dt: {latest_p['rank_dt']}, Tran Dt: {latest_p['tran_dt']} -> End Dt: {latest_p['end_dt']}) ---"
    )
    if latest_p["holdings"]:
        h_df = pd.DataFrame([
            {
                "ticker": h["ticker"],
                "country": h["country_code"],
                "Start": h["start_price"],
                "End": h["end_price"],
                "Pct%": h["pct"],
                "Rank": h["rank"],
                **h["factors"],
            }
            for h in latest_p["holdings"]
        ])
        print(h_df.to_string(index=False))
    else:
        print("Held 100% Cash in latest period.")


if __name__ == "__main__":
    main()