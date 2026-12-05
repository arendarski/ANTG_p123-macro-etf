from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any
import pandas as pd

from backend.db.repository import DataRepository
from backend.engine.context import EvaluationContext, PreloadedData
from backend.engine.factors_macro import compute_macro_spreads
from backend.engine.parser import evaluate_bool_rule, evaluate_rule
from backend.engine.ranking import (
    compute_percentile_ranks,
    evaluate_ranking_tree,
    re_normalize_composite_ranks,
)


@dataclass
class RuleItem:
    expr: str
    enabled: bool = True


@dataclass
class RankingSpec:
    mode: str = "quick"
    formula: str = "RealYield10Y"
    factors: list[dict[str, Any]] = field(default_factory=list)
    ranking_system_id: str | None = None
    sort_dir: str = "DESC"
    sort_style: str = "top"
    na_mode: str = "incl_na"


@dataclass
class ScreenConfig:
    universe_id: str = "COUNTRY_ETFS_ALL"
    benchmark: str = "ACWI"
    max_stocks: int = 0
    rules: list[RuleItem] = field(default_factory=list)
    ranking: RankingSpec = field(default_factory=RankingSpec)


@dataclass
class ScreenResult:
    rank_dt: date
    total_universe: int
    funnel: list[dict[str, Any]]
    columns: list[str]
    rows: pd.DataFrame
    passing_untruncated: pd.DataFrame
    all_ranked: pd.DataFrame


def run_screen(
    repo: DataRepository,
    config: ScreenConfig,
    as_of: date,
    preloaded: PreloadedData | None = None,
) -> ScreenResult:
    ctx = EvaluationContext(
        repo=repo,
        rank_dt=as_of,
        universe_id=config.universe_id,
        benchmark_ticker=config.benchmark,
        preloaded=preloaded,
    )
    ctx.initialize()
    compute_macro_spreads(ctx)

    rank_dt = as_of
    if not ctx.data.empty and ctx.data["PriceDate"].notna().any():
        rank_dt = pd.to_datetime(ctx.data["PriceDate"]).max().date()

    total_n = len(ctx.data)
    if total_n == 0:
        return ScreenResult(
            rank_dt=rank_dt,
            total_universe=0,
            funnel=[],
            columns=[],
            rows=ctx.data,
            passing_untruncated=ctx.data,
            all_ranked=ctx.data,
        )

    rspec = config.ranking
    if rspec.mode == "quick" and rspec.formula.strip():
        raw_scores = evaluate_rule(ctx, rspec.formula.strip())
        ctx.data["Rank"] = compute_percentile_ranks(
            raw_scores,
            sort_ascending=(rspec.sort_dir.upper() == "ASC"),
            sort_style=rspec.sort_style,
            incl_na=rspec.na_mode,
        )
    elif rspec.mode == "composite" and rspec.factors:
        rank_df = pd.DataFrame(index=ctx.data.index)
        weights: dict[str, float] = {}
        for i, f in enumerate(rspec.factors):
            f_expr = f["formula"].strip()
            col_key = f"__rf_{i}"
            raw_f = evaluate_rule(ctx, f_expr)
            rank_df[col_key] = compute_percentile_ranks(
                raw_f,
                sort_ascending=bool(f.get("sort_asc", False)),
                sort_style=rspec.sort_style,
                incl_na=rspec.na_mode,
            )
            weights[col_key] = float(f.get("weight", 1.0))
        ctx.data["Rank"] = re_normalize_composite_ranks(
            weights, rank_df, sort_style=rspec.sort_style, incl_na=rspec.na_mode
        )
    elif rspec.mode == "ranking_system" and rspec.ranking_system_id:
        rs_spec = preloaded.ranking_system_spec if preloaded is not None else None
        if rs_spec is None:
            rs_record = repo.get_ranking_system(rspec.ranking_system_id)
            if not rs_record:
                raise ValueError(f"Ranking system '{rspec.ranking_system_id}' not found")
            rs_spec = rs_record["spec"]
        ctx.data["Rank"] = evaluate_ranking_tree(
            ctx.data,
            rs_spec,
            evaluate_rule_fn=lambda expr: evaluate_rule(ctx, expr),
        )
    else:
        ctx.data["Rank"] = 100.0

    active_mask = pd.Series(True, index=ctx.data.index)
    funnel: list[dict[str, Any]] = []

    for idx, rule in enumerate(config.rules, start=1):
        clean_expr = rule.expr.split("//")[0].strip()
        if not rule.enabled or not clean_expr:
            funnel.append({
                "rule_idx": idx,
                "expr": rule.expr,
                "enabled": False,
                "passed_count": int(active_mask.sum()),
            })
            continue

        rule_mask = evaluate_bool_rule(ctx, clean_expr)
        active_mask = active_mask & rule_mask
        funnel.append({
            "rule_idx": idx,
            "expr": rule.expr,
            "enabled": True,
            "passed_count": int(active_mask.sum()),
        })

    passing_untruncated = ctx.data[active_mask].sort_values(
        by=["Rank", "ticker"], ascending=[False, True]
    ).reset_index(drop=True)

    passing = (
        passing_untruncated.head(config.max_stocks).copy()
        if config.max_stocks and config.max_stocks > 0
        else passing_untruncated.copy()
    )

    base_cols = ["ticker", "name", "country_code", "region", "Last", "Rank"]
    extra_cols = [c for c in ctx.referenced_columns if c not in base_cols and c in ctx.data.columns]
    columns = base_cols + extra_cols

    return ScreenResult(
        rank_dt=rank_dt,
        total_universe=total_n,
        funnel=funnel,
        columns=columns,
        rows=passing,
        passing_untruncated=passing_untruncated,
        all_ranked=ctx.data,
    )