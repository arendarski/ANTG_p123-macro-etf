from __future__ import annotations

from typing import Any, Callable
import numpy as np
import pandas as pd


RANKING_METHOD_MAP: dict[str, tuple[str, str]] = {
    "percentile_na_neutral": ("neutral", "na_neutral"),
    "percentile_na_negative": ("top", "incl_na"),
    "percentile_excl_na": ("top", "excl_na"),
}


def resolve_ranking_method_params(ranking_method: str) -> tuple[str, str]:
    """Maps a Ranking System method identifier to (sort_style, incl_na)."""
    return RANKING_METHOD_MAP.get(ranking_method, ("neutral", "na_neutral"))


def _rank_by_scope(
    raw: pd.Series,
    data_df: pd.DataFrame,
    scope: str,
    sort_ascending: bool,
    sort_style: str,
    incl_na: str,
) -> pd.Series:
    scope_col_map = {
        "universe": None,
        "region": "region",
        "country": "country_code",
    }
    group_col = scope_col_map.get(scope.lower())
    if group_col is None or group_col not in data_df.columns:
        return compute_percentile_ranks(
            raw,
            sort_ascending=sort_ascending,
            sort_style=sort_style,
            incl_na=incl_na,
        )

    ranked = pd.Series(np.nan, index=data_df.index, dtype=float)
    for _, grp_idx in data_df.groupby(group_col, dropna=False).groups.items():
        ranked.loc[grp_idx] = compute_percentile_ranks(
            raw.loc[grp_idx],
            sort_ascending=sort_ascending,
            sort_style=sort_style,
            incl_na=incl_na,
        )
    return ranked


def _evaluate_tree_node(
    node: dict[str, Any],
    data_df: pd.DataFrame,
    evaluate_rule_fn: Callable[[str], pd.Series],
    sort_style: str,
    incl_na: str,
) -> pd.Series:
    node_type = str(node.get("type", "formula")).lower()

    if node_type == "formula":
        expr = str(node.get("formula", "")).strip()
        if not expr:
            return pd.Series(np.nan, index=data_df.index, dtype=float)

        raw = evaluate_rule_fn(expr)
        rank_type = str(node.get("rank_type", "higher")).lower()
        scope = str(node.get("scope", "universe")).lower()

        if rank_type == "boolean":
            bool_num = pd.Series(np.nan, index=data_df.index, dtype=float)
            notna_mask = raw.notna()
            if notna_mask.any():
                vals = raw.loc[notna_mask].astype(float)
                bool_num.loc[notna_mask] = np.where(vals != 0.0, 1.0, 0.0)
            raw_for_rank = bool_num
            sort_asc = False
        else:
            raw_for_rank = pd.to_numeric(raw, errors="coerce")
            sort_asc = rank_type == "lower"

        return _rank_by_scope(
            raw_for_rank,
            data_df=data_df,
            scope=scope,
            sort_ascending=sort_asc,
            sort_style=sort_style,
            incl_na=incl_na,
        )

    children = node.get("children") or []
    if not children:
        return pd.Series(np.nan, index=data_df.index, dtype=float)

    raw_weights = [max(0.0, float(c.get("weight", 0.0))) for c in children]
    all_zero = all(w == 0.0 for w in raw_weights)
    active_children = [
        (c, 1.0 if all_zero else w)
        for c, w in zip(children, raw_weights)
        if all_zero or w > 0.0
    ]

    weighted_sum = pd.Series(0.0, index=data_df.index, dtype=float)
    valid_w_sum = pd.Series(0.0, index=data_df.index, dtype=float)

    for child_node, w in active_children:
        child_rank = _evaluate_tree_node(
            child_node,
            data_df=data_df,
            evaluate_rule_fn=evaluate_rule_fn,
            sort_style=sort_style,
            incl_na=incl_na,
        )
        not_na = child_rank.notna()
        weighted_sum += child_rank.fillna(0.0) * w
        valid_w_sum += not_na.astype(float) * w

    composite_raw = pd.Series(np.nan, index=data_df.index, dtype=float)
    has_valid = valid_w_sum > 0
    composite_raw.loc[has_valid] = weighted_sum.loc[has_valid] / valid_w_sum.loc[has_valid]

    sort_dir = str(node.get("sort_dir", "DESC")).upper()
    if sort_dir == "SUM":
        return composite_raw.round(2)

    return compute_percentile_ranks(
        composite_raw,
        sort_ascending=(sort_dir == "ASC"),
        sort_style=sort_style,
        incl_na=incl_na,
    )


def evaluate_ranking_tree(
    data_df: pd.DataFrame,
    spec: dict[str, Any],
    evaluate_rule_fn: Callable[[str], pd.Series],
) -> pd.Series:
    """Evaluates a recursive Portfolio123-style Ranking System factor tree."""
    root = spec.get("root")
    if not root:
        return pd.Series(100.0, index=data_df.index, dtype=float)
    sort_style, incl_na = resolve_ranking_method_params(
        str(spec.get("ranking_method", "percentile_na_neutral"))
    )
    return _evaluate_tree_node(
        root,
        data_df=data_df,
        evaluate_rule_fn=evaluate_rule_fn,
        sort_style=sort_style,
        incl_na=incl_na,
    )


def compute_percentile_ranks(
    series: pd.Series,
    sort_ascending: bool = False,
    sort_style: str = "top",      # "top" or "neutral"
    incl_na: str = "incl_na",     # "incl_na" (penalty), "excl_na", or "na_neutral"
) -> pd.Series:
    """
    Computes Portfolio123 percentile ranks (0.0 to 100.0).
    Matches exact formulas from P123 Ranking System Computations Guide.
    """
    n = len(series)
    if n == 0:
        return pd.Series(dtype=float, index=series.index)

    valid_mask = series.notna()
    n_valid = int(valid_mask.sum())
    out = pd.Series(np.nan, index=series.index, dtype=float)

    if n_valid == 0:
        if incl_na == "na_neutral":
            out[:] = 50.0
        return out

    vals = series[valid_mask].astype(float)
    tie_method = "min" if sort_style == "top" else "average"
    order = vals.rank(ascending=sort_ascending, method=tie_method)

    div_n = n if incl_na == "incl_na" else n_valid

    if sort_style == "top":
        out.loc[valid_mask] = 100.0 - (order - 1.0) * (100.0 / div_n)
    else:
        out.loc[valid_mask] = 100.0 - order * (100.0 / div_n)

    if incl_na == "incl_na":
        step = 100.0 / n
        min_valid_rank = float(out.loc[valid_mask].min())
        out.loc[~valid_mask] = max(0.0, min_valid_rank - step)
    elif incl_na == "na_neutral":
        out.loc[~valid_mask] = float(out.loc[valid_mask].median())

    return out.round(2)


def re_normalize_composite_ranks(
    weights: dict[str, float],
    factor_ranks: pd.DataFrame,
    sort_style: str = "top",
    incl_na: str = "incl_na",
) -> pd.Series:
    """
    Combines factor ranks using weights (normalized per row across valid factors),
    then re-normalizes the weighted average back to 0-100 percentiles.
    """
    total_w = sum(weights.values())
    if total_w <= 0:
        return pd.Series(np.nan, index=factor_ranks.index, dtype=float)

    weighted_sum = pd.Series(0.0, index=factor_ranks.index, dtype=float)
    valid_w_sum = pd.Series(0.0, index=factor_ranks.index, dtype=float)

    for col, w in weights.items():
        if col in factor_ranks.columns and w > 0:
            col_s = factor_ranks[col]
            not_na = col_s.notna()
            weighted_sum += col_s.fillna(0.0) * w
            valid_w_sum += not_na.astype(float) * w

    composite_raw = pd.Series(np.nan, index=factor_ranks.index, dtype=float)
    has_valid = valid_w_sum > 0
    composite_raw.loc[has_valid] = weighted_sum.loc[has_valid] / valid_w_sum.loc[has_valid]

    return compute_percentile_ranks(
        composite_raw,
        sort_ascending=False,
        sort_style=sort_style,
        incl_na=incl_na,
    )