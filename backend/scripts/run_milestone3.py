from __future__ import annotations

import argparse
from datetime import date
import pandas as pd

from backend.db.repository import DuckDBRepository
from backend.engine.context import EvaluationContext
from backend.engine.factors_macro import compute_macro_spreads
from backend.engine.parser import evaluate_bool_rule, evaluate_rule
from backend.engine.ranking import compute_percentile_ranks


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 3 (Parser, Context & Ranking)")
    parser.add_argument("--as-of", default="2026-11-25", help="As-Of Date (YYYY-MM-DD)")
    args = parser.parse_args()

    as_of = date.fromisoformat(args.as_of)
    repo = DuckDBRepository()

    print(f"1. Initializing Point-in-Time EvaluationContext as of {as_of}...")
    ctx = EvaluationContext(repo=repo, rank_dt=as_of, universe_id="COUNTRY_ETFS_ALL")
    ctx.initialize()
    compute_macro_spreads(ctx)
    print(f"   Context loaded for {len(ctx.data)} active Country ETFs.")

    rules = [
        "Close(0) > SMA(200) // Price in long-term uptrend",
        "RealYield10Y > -1.0 AND Close(0) > Close(60) // Real yield & 3M momentum",
        "ShowVar(@Spread, YieldCurve) // Log yield curve slope",
    ]

    print("\n2. Executing Portfolio123 Rule Funnel:")
    active_mask = pd.Series(True, index=ctx.data.index)
    print(f"   Totals: {len(ctx.data)} ETFs in universe")

    for idx, r_str in enumerate(rules, start=1):
        rule_clean = r_str.split("//")[0].strip()
        pass_series = evaluate_bool_rule(ctx, rule_clean)
        active_mask = active_mask & pass_series
        print(f"   Rule {idx}: {rule_clean:48s} -> {int(active_mask.sum()):2d}/{len(ctx.data)} passed")

    print("\n3. Computing Quick Rank: RealYield10Y (#Top Percentile)...")
    rank_scores = evaluate_rule(ctx, "RealYield10Y")
    ctx.data["Rank"] = compute_percentile_ranks(
        rank_scores,
        sort_ascending=False,
        sort_style="top",
        incl_na="incl_na",
    )

    results = ctx.data[active_mask].sort_values("Rank", ascending=False).copy()

    display_cols = ["ticker", "name", "country_code", "region", "Last", "Rank"]
    for col in ctx.referenced_columns:
        if col not in display_cols and col in results.columns:
            display_cols.append(col)

    print(f"\n=== SCREEN RESULTS: Rank data as of {as_of} ===")
    print(f"Passing: {len(results)} of {len(ctx.data)} ETFs")
    print(results[display_cols].to_string(index=False))


if __name__ == "__main__":
    main()