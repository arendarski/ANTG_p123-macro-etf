from __future__ import annotations

from typing import Any
from lark import Lark, Transformer
from lark.exceptions import VisitError
import numpy as np
import pandas as pd

from backend.engine.context import EvaluationContext
from backend.engine.factors_macro import (
    compute_macro_spreads,
    resolve_macro_column,
    resolve_macro_grading,
    resolve_macro_lag,
    resolve_macro_zscore,
)
from backend.engine.factors_tech import (
    compute_close,
    compute_sma,
    compute_rsi,
    compute_return_pct,
    compute_avg_daily_tot,
    compute_dividend_yield,
)
from backend.engine.ranking import compute_percentile_ranks

P123_GRAMMAR = r"""
    ?start: expr

    ?expr: or_expr

    ?or_expr: and_expr ((_OR_KW | "||") and_expr)*
    ?and_expr: not_expr ((_AND_KW | "&&") not_expr)*
    ?not_expr: (_NOT_KW | "!") not_expr       -> logical_not
             | comp_expr

    ?comp_expr: arith_expr (COMP_OP arith_expr)?

    ?arith_expr: term ((ADD_OP | SUB_OP) term)*
    ?term: factor ((MUL_OP | DIV_OP) factor)*
    ?factor: "-" factor                      -> neg
           | "+" factor                      -> pos
           | VAR_NAME ":" factor             -> var_assign
           | power
    ?power: atom ("^" factor)?

    ?atom: NUMBER                            -> number
         | ESCAPED_STRING                    -> string
         | TRUE_KW                           -> bool_true
         | FALSE_KW                          -> bool_false
         | NA_KW                             -> val_na
         | HASH_CONST                        -> hash_const
         | SET_SHOW_KW "(" VAR_NAME "," expr ")" -> set_show_var
         | VAR_NAME                          -> var_ref
         | IDENT "(" [arg_list] ")"          -> func_call
         | IDENT                             -> identifier
         | "(" expr ")"

    arg_list: expr ("," expr)*

    _OR_KW.2: /OR\b/i
    _AND_KW.2: /AND\b/i
    _NOT_KW.2: /NOT\b/i
    TRUE_KW.2: /TRUE\b/i
    FALSE_KW.2: /FALSE\b/i
    NA_KW.2: /NA\b/i
    SET_SHOW_KW.2: /(ShowVar|SetVar)\b/i

    COMP_OP: ">=" | "<=" | "!=" | "==" | "=" | ">" | "<"
    ADD_OP: "+"
    SUB_OP: "-"
    MUL_OP: "*"
    DIV_OP: "/"

    VAR_NAME: /@[a-zA-Z0-9_]+/
    HASH_CONST: /#[a-zA-Z0-9_]+/
    IDENT: /[a-zA-Z_][a-zA-Z0-9_%]*/

    %import common.NUMBER
    %import common.ESCAPED_STRING
    %import common.WS
    %ignore WS
    %ignore /\/\/[^\n]*/
"""

PARSER = Lark(P123_GRAMMAR, start="start", parser="lalr")


def _to_kleene_bool(val: Any, index: pd.Index) -> pd.Series:
    if isinstance(val, pd.Series):
        if str(val.dtype) == "boolean":
            return val
        if val.dtype == bool:
            return val.astype("boolean")
        out = pd.Series(pd.NA, index=index, dtype="boolean")
        valid = val.notna()
        out.loc[valid] = (val.loc[valid] != 0).astype("boolean")
        return out
    try:
        if val is None or pd.isna(val):
            return pd.Series(pd.NA, index=index, dtype="boolean")
    except (TypeError, ValueError):
        pass
    return pd.Series(bool(val), index=index, dtype="boolean")


def _to_strict_bool(val: Any, index: pd.Index) -> pd.Series:
    return _to_kleene_bool(val, index).fillna(False).astype(bool)


def _to_numeric_for_math(val: Any) -> Any:
    """Converts booleans / nullable 'boolean' Series into float64 (True->1.0, False->0.0, NA->nan)."""
    if isinstance(val, pd.Series):
        if str(val.dtype) == "boolean" or val.dtype == bool:
            arr = np.where(val.isna(), np.nan, np.where(val.fillna(False), 1.0, 0.0))
            return pd.Series(arr, index=val.index, dtype=float)
        if not pd.api.types.is_numeric_dtype(val):
            raise ValueError(f"Cannot perform arithmetic on non-numeric column/values (dtype={val.dtype})")
        return val.astype(float)
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    if isinstance(val, str):
        raise ValueError(f"Cannot perform arithmetic on string '{val}'")
    return val


def _require_args(fname: str, arg_values: list[Any], min_args: int, max_args: int | None = None) -> None:
    n = len(arg_values)
    if n < min_args:
        raise ValueError(f"{fname}() requires at least {min_args} argument(s), got {n}")
    if max_args is not None and n > max_args:
        raise ValueError(f"{fname}() accepts at most {max_args} argument(s), got {n}")


def _require_int_range(fname: str, param: str, val: Any, min_v: int, max_v: int | None = None) -> int:
    if isinstance(val, (pd.Series, bool, str)):
        raise ValueError(f"{fname}() parameter '{param}' must be an integer")
    iv = int(val)
    if iv < min_v or (max_v is not None and iv > max_v):
        bound_str = f">= {min_v}" if max_v is None else f"between {min_v} and {max_v}"
        raise ValueError(f"{fname}() parameter '{param}' must be {bound_str}, got {iv}")
    return iv


class P123Evaluator(Transformer):
    def __init__(self, ctx: EvaluationContext) -> None:
        super().__init__()
        self.ctx = ctx

    def number(self, args) -> float:
        return float(args[0])

    def string(self, args) -> str:
        return str(args[0])[1:-1]

    def bool_true(self, _) -> bool:
        return True

    def bool_false(self, _) -> bool:
        return False

    def val_na(self, _) -> float:
        return np.nan

    def hash_const(self, args) -> str:
        return str(args[0]).upper()

    def neg(self, args) -> Any:
        return -_to_numeric_for_math(args[0])

    def pos(self, args) -> Any:
        return _to_numeric_for_math(args[0])

    def var_ref(self, args) -> Any:
        name = str(args[0])
        if name in self.ctx.variables:
            return self.ctx.variables[name]
        if name in self.ctx.data.columns:
            return self.ctx.data[name]
        raise ValueError(f"Undefined variable: '{name}'")

    def var_assign(self, args) -> Any:
        name = str(args[0])
        val = args[1]
        self.ctx.variables[name] = val
        self.ctx.data[name] = val
        self._add_ref(name)
        return val

    def set_show_var(self, args) -> pd.Series:
        kw = str(args[0]).upper()
        name = str(args[1])
        val = args[2]
        self.ctx.variables[name] = val
        self.ctx.data[name] = val
        if kw == "SHOWVAR":
            self._add_ref(name)
        return pd.Series(True, index=self.ctx.data.index, dtype="boolean")

    def _add_ref(self, col: str) -> None:
        if col not in self.ctx.referenced_columns:
            self.ctx.referenced_columns.append(col)

    def identifier(self, args) -> Any:
        raw_token = str(args[0])
        token = raw_token.upper()

        for col in self.ctx.data.columns:
            if col.upper() == token:
                self._add_ref(col)
                return self.ctx.data[col]

        if token in ("PRICE", "LAST", "CLOSE"):
            self._add_ref("Price")
            return self.ctx.data["Price"]
        elif token == "YIELD":
            s = compute_dividend_yield(self.ctx)
            self.ctx.data["Yield"] = s
            self._add_ref("Yield")
            return s
        elif token in ("RET1W%CHG", "RET4W%CHG", "RET3M%CHG", "RET6M%CHG", "RET1Y%CHG"):
            bars_map = {"RET1W%CHG": 5, "RET4W%CHG": 20, "RET3M%CHG": 62, "RET6M%CHG": 125, "RET1Y%CHG": 252}
            bars = bars_map[token]
            s = compute_return_pct(self.ctx, bars=bars)
            self.ctx.data[raw_token] = s
            self._add_ref(raw_token)
            return s

        compute_macro_spreads(self.ctx)
        for col in self.ctx.data.columns:
            if col.upper() == token:
                self._add_ref(col)
                return self.ctx.data[col]

        raise ValueError(f"Unknown factor or identifier: '{raw_token}'")

    def func_call(self, args) -> Any:
        fname = str(args[0]).upper()
        arg_values = args[1] if len(args) > 1 and args[1] is not None else []

        if fname == "CLOSE":
            _require_args("Close", arg_values, 1, 1)
            bars = _require_int_range("Close", "bars", arg_values[0], 0, 500)
            col = "Price" if bars == 0 else f"Close_{bars}"
            s = compute_close(self.ctx, bars=bars)
            self.ctx.data[col] = s
            self._add_ref(col)
            return s

        elif fname == "SMA":
            _require_args("SMA", arg_values, 1, 2)
            bars = _require_int_range("SMA", "bars", arg_values[0], 2, 500)
            offset = _require_int_range("SMA", "offset", arg_values[1], 0, 500) if len(arg_values) > 1 else 0
            col = f"SMA_{bars}" if offset == 0 else f"SMA_{bars}_{offset}"
            s = compute_sma(self.ctx, bars, offset)
            self.ctx.data[col] = s
            self._add_ref(col)
            return s

        elif fname == "RSI":
            _require_args("RSI", arg_values, 1, 2)
            bars = _require_int_range("RSI", "bars", arg_values[0], 2, 200)
            offset = _require_int_range("RSI", "offset", arg_values[1], 0, 500) if len(arg_values) > 1 else 0
            col = f"RSI_{bars}" if offset == 0 else f"RSI_{bars}_{offset}"
            s = compute_rsi(self.ctx, bars, offset)
            self.ctx.data[col] = s
            self._add_ref(col)
            return s

        elif fname in ("RET%CHG", "RET_PCT_CHG"):
            _require_args("Ret%Chg", arg_values, 1, 2)
            bars = _require_int_range("Ret%Chg", "bars", arg_values[0], 1, 500)
            offset = _require_int_range("Ret%Chg", "offset", arg_values[1], 0, 500) if len(arg_values) > 1 else 0
            col = f"Ret{bars}d%Chg" if offset == 0 else f"Ret{bars}d%Chg_{offset}"
            s = compute_return_pct(self.ctx, bars, offset)
            self.ctx.data[col] = s
            self._add_ref(col)
            return s

        elif fname == "AVGDAILYTOT":
            _require_args("AvgDailyTot", arg_values, 1, 1)
            bars = _require_int_range("AvgDailyTot", "bars", arg_values[0], 1, 500)
            col = f"AvgDailyTot_{bars}"
            s = compute_avg_daily_tot(self.ctx, bars)
            self.ctx.data[col] = s
            self._add_ref(col)
            return s

        elif fname == "MACRO":
            _require_args("Macro", arg_values, 1, 2)
            if not isinstance(arg_values[0], str):
                raise ValueError("Macro() first argument must be a quoted indicator string")
            ind_name = arg_values[0]
            offset = _require_int_range("Macro", "offset", arg_values[1], 0, 200) if len(arg_values) > 1 else 0
            col = f"{ind_name}_{offset}" if offset > 0 else ind_name
            s = resolve_macro_column(self.ctx, ind_name, offset=offset)
            self.ctx.data[col] = s
            self._add_ref(col)
            return s

        elif fname == "MACROLAG":
            _require_args("MacroLag", arg_values, 1, 1)
            if not isinstance(arg_values[0], str):
                raise ValueError("MacroLag() argument must be a quoted indicator string")
            ind_name = arg_values[0]
            col = f"Lag({ind_name})"
            s = resolve_macro_lag(self.ctx, ind_name)
            self.ctx.data[col] = s
            self._add_ref(col)
            return s

        elif fname == "MACROGRADING":
            _require_args("MacroGrading", arg_values, 1, 1)
            if not isinstance(arg_values[0], str):
                raise ValueError("MacroGrading() argument must be a quoted indicator string")
            ind_name = arg_values[0]
            col = f"Grade({ind_name})"
            s = resolve_macro_grading(self.ctx, ind_name)
            self.ctx.data[col] = s
            self._add_ref(col)
            return s

        elif fname == "MACROZ":
            _require_args("MacroZ", arg_values, 1, 3)
            if not isinstance(arg_values[0], str):
                raise ValueError("MacroZ() first argument must be a quoted indicator string")
            ind_name = arg_values[0]
            min_obs = _require_int_range("MacroZ", "min_obs", arg_values[1], 2, 500) if len(arg_values) > 1 else 12
            clip = float(arg_values[2]) if len(arg_values) > 2 else 4.0
            if clip <= 0:
                raise ValueError("MacroZ() parameter 'clip' must be > 0")
            col = f"MacroZ({ind_name})"
            s = resolve_macro_zscore(self.ctx, ind_name, min_obs=min_obs, clip=clip)
            self.ctx.data[col] = s
            self._add_ref(col)
            return s

        elif fname == "BOUND":
            _require_args("Bound", arg_values, 3, 3)
            v = _to_numeric_for_math(arg_values[0])
            mn, mx = float(arg_values[1]), float(arg_values[2])
            if isinstance(v, pd.Series):
                return v.clip(lower=mn, upper=mx)
            return np.nan if pd.isna(v) else min(max(float(v), mn), mx)

        elif fname == "FRANK":
            _require_args("FRank", arg_values, 1, 5)
            if not isinstance(arg_values[0], str):
                raise ValueError("FRank() first argument must be a quoted formula string")
            expr_str = arg_values[0]
            scope = str(arg_values[1]).upper() if len(arg_values) > 1 else "#ALL"
            scope_col_map = {
                "#ALL": None,
                "#REGION": "region",
                "#COUNTRY": "country_code",
                "#FAMILY": "family",
                "#ASSETCLASS": "asset_type",
            }
            if scope not in scope_col_map:
                raise ValueError(
                    f"Unsupported FRank scope '{scope}'. Supported: {list(scope_col_map.keys())}"
                )

            sort_dir = str(arg_values[2]).upper() if len(arg_values) > 2 else "#DESC"
            if sort_dir not in ("#DESC", "#ASC"):
                raise ValueError(f"Invalid FRank sort '{sort_dir}'. Use #DESC or #ASC")
            sort_asc = sort_dir == "#ASC"

            sort_style = "neutral" if (len(arg_values) > 4 and str(arg_values[4]).upper() == "#NEUTRAL") else "top"
            incl_na = "incl_na"
            if len(arg_values) > 3:
                ina = str(arg_values[3]).upper()
                if "NEUTRAL" in ina:
                    incl_na = "na_neutral"
                elif "EXCL" in ina:
                    incl_na = "excl_na"

            inner_series = evaluate_rule(self.ctx, expr_str)
            group_col = scope_col_map[scope]
            if group_col is None:
                ranked = compute_percentile_ranks(
                    inner_series, sort_ascending=sort_asc, sort_style=sort_style, incl_na=incl_na
                )
            else:
                ranked = pd.Series(np.nan, index=self.ctx.data.index, dtype=float)
                for _, grp_idx in self.ctx.data.groupby(group_col, dropna=False).groups.items():
                    ranked.loc[grp_idx] = compute_percentile_ranks(
                        inner_series.loc[grp_idx],
                        sort_ascending=sort_asc,
                        sort_style=sort_style,
                        incl_na=incl_na,
                    )

            is_default = (scope == "#ALL" and sort_dir == "#DESC" and incl_na == "incl_na" and sort_style == "top")
            col = f"FRank({expr_str})" if is_default else f"FRank({expr_str},{scope},{sort_dir},{incl_na},{sort_style})"
            self.ctx.data[col] = ranked
            self._add_ref(col)
            return ranked

        elif fname == "EVAL":
            _require_args("Eval", arg_values, 3, 3)
            cond = _to_strict_bool(arg_values[0], self.ctx.data.index)
            val_t, val_f = arg_values[1], arg_values[2]
            s_t = val_t if isinstance(val_t, pd.Series) else pd.Series(val_t, index=self.ctx.data.index)
            s_f = val_f if isinstance(val_f, pd.Series) else pd.Series(val_f, index=self.ctx.data.index)

            if str(s_t.dtype) == "boolean" or str(s_f.dtype) == "boolean":
                s_t = _to_kleene_bool(s_t, self.ctx.data.index)
                s_f = _to_kleene_bool(s_f, self.ctx.data.index)
                return s_t.where(cond, s_f)

            if pd.api.types.is_string_dtype(s_t) or pd.api.types.is_string_dtype(s_f) or s_t.dtype == object or s_f.dtype == object:
                try:
                    return s_t.astype(float).where(cond, s_f.astype(float))
                except (ValueError, TypeError):
                    return s_t.astype(object).where(cond, s_f.astype(object))

            return s_t.astype(float).where(cond, s_f.astype(float))

        elif fname == "ISNA":
            _require_args("IsNA", arg_values, 2, 2)
            v, fb = arg_values[0], arg_values[1]
            if isinstance(v, pd.Series):
                return v.fillna(fb)
            return fb if pd.isna(v) else v

        elif fname == "BETWEEN":
            _require_args("Between", arg_values, 3, 3)
            v, mn, mx = arg_values[0], arg_values[1], arg_values[2]
            ge = self.comp_expr([v, ">=", mn])
            le = self.comp_expr([v, "<=", mx])
            return self.and_expr([ge, le])

        elif fname == "ABS":
            _require_args("Abs", arg_values, 1, 1)
            return abs(_to_numeric_for_math(arg_values[0]))

        raise NotImplementedError(f"Function '{fname}' not yet implemented in MVP")

    def arg_list(self, args) -> list[Any]:
        return args

    def comp_expr(self, args) -> Any:
        if len(args) == 1:
            return args[0]
        left, op, right = args[0], str(args[1]), args[2]

        right_is_na = not isinstance(right, pd.Series) and pd.isna(right)
        left_is_na = not isinstance(left, pd.Series) and pd.isna(left)

        if right_is_na or left_is_na:
            target = left if right_is_na else right
            is_na_mask = (
                target.isna()
                if isinstance(target, pd.Series)
                else pd.Series(pd.isna(target), index=self.ctx.data.index)
            )
            if op in ("=", "=="):
                return is_na_mask.astype("boolean")
            if op == "!=":
                return (~is_na_mask).astype("boolean")
            return pd.Series(pd.NA, index=self.ctx.data.index, dtype="boolean")

        try:
            if op in ("=", "=="):
                raw = left == right
            elif op == "!=":
                raw = left != right
            elif op == ">":
                raw = left > right
            elif op == "<":
                raw = left < right
            elif op == ">=":
                raw = left >= right
            elif op == "<=":
                raw = left <= right
            else:
                raise ValueError(f"Unknown comparison operator: {op}")
        except TypeError as ex:
            raise ValueError(f"Invalid comparison '{op}' between incompatible types: {ex}")

        if isinstance(raw, pd.Series):
            out = raw.astype("boolean")
            na_mask = pd.Series(False, index=self.ctx.data.index)
            if isinstance(left, pd.Series):
                na_mask = na_mask | left.isna()
            if isinstance(right, pd.Series):
                na_mask = na_mask | right.isna()
            out.loc[na_mask] = pd.NA
            return out
        return raw

    def and_expr(self, args) -> pd.Series:
        res = _to_kleene_bool(args[0], self.ctx.data.index)
        for item in args[1:]:
            res = res & _to_kleene_bool(item, self.ctx.data.index)
        return res

    def or_expr(self, args) -> pd.Series:
        res = _to_kleene_bool(args[0], self.ctx.data.index)
        for item in args[1:]:
            res = res | _to_kleene_bool(item, self.ctx.data.index)
        return res

    def logical_not(self, args) -> pd.Series:
        return ~_to_kleene_bool(args[0], self.ctx.data.index)

    def arith_expr(self, args) -> Any:
        res = _to_numeric_for_math(args[0])
        i = 1
        while i < len(args):
            op = str(args[i])
            val = _to_numeric_for_math(args[i + 1])
            res = (res + val) if op == "+" else (res - val)
            i += 2
        return res

    def term(self, args) -> Any:
        res = _to_numeric_for_math(args[0])
        i = 1
        while i < len(args):
            op = str(args[i])
            val = _to_numeric_for_math(args[i + 1])
            if op == "*":
                res = res * val
            else:
                if not isinstance(val, pd.Series) and val == 0:
                    res = (
                        pd.Series(np.nan, index=self.ctx.data.index, dtype=float)
                        if isinstance(res, pd.Series)
                        else np.nan
                    )
                else:
                    res = res / val
                    if isinstance(res, pd.Series):
                        res = res.replace([np.inf, -np.inf], np.nan)
                    elif isinstance(res, float) and not np.isfinite(res):
                        res = np.nan
            i += 2
        return res

    def power(self, args) -> Any:
        if len(args) == 1:
            return args[0]
        base = _to_numeric_for_math(args[0])
        exp = _to_numeric_for_math(args[1])
        res = base ** exp
        if isinstance(res, pd.Series):
            return res.replace([np.inf, -np.inf], np.nan)
        if isinstance(res, float) and not np.isfinite(res):
            return np.nan
        return res


def evaluate_rule(ctx: EvaluationContext, expr: str) -> pd.Series:
    tree = PARSER.parse(expr)
    evaluator = P123Evaluator(ctx)
    try:
        result = evaluator.transform(tree)
    except VisitError as vex:
        if vex.orig_exc is not None:
            raise vex.orig_exc
        raise
    if not isinstance(result, pd.Series):
        result = pd.Series(result, index=ctx.data.index)
    return result


def evaluate_bool_rule(ctx: EvaluationContext, expr: str) -> pd.Series:
    s = evaluate_rule(ctx, expr)
    return _to_strict_bool(s, ctx.data.index)