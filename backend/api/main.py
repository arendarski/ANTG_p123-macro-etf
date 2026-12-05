from __future__ import annotations

import logging
import math
from contextlib import asynccontextmanager
from datetime import date
from typing import Any, Literal
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from lark.exceptions import LarkError
from pydantic import BaseModel, Field

from backend.db.repository import DuckDBRepository
from backend.engine.parser import PARSER
from backend.engine.screener import RankingSpec, RuleItem, ScreenConfig, run_screen
from backend.engine.backtester import BacktestConfig, run_backtest

logger = logging.getLogger("p123.api")
repo = DuckDBRepository()


@asynccontextmanager
async def lifespan(_: FastAPI):
    repo.init_schema()
    yield


app = FastAPI(title="Portfolio123 Macro ETF Replica API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class RuleDTO(BaseModel):
    expr: str = Field(max_length=2000)
    enabled: bool = True


class CompositeFactorDTO(BaseModel):
    formula: str = Field(min_length=1, max_length=1000)
    weight: float = Field(default=1.0, ge=0.0, le=10000.0)
    sort_asc: bool = False


class RankingDTO(BaseModel):
    mode: Literal["quick", "composite", "ranking_system", "none"] = "quick"
    formula: str = Field(default="RealYield10Y", max_length=1000)
    factors: list[CompositeFactorDTO] = Field(default_factory=list)
    ranking_system_id: str | None = Field(default=None, max_length=64)
    sort_dir: Literal["DESC", "ASC"] = "DESC"
    sort_style: Literal["top", "neutral"] = "top"
    na_mode: Literal["incl_na", "na_neutral", "excl_na"] = "incl_na"


class RankingTreeNodeDTO(BaseModel):
    id: str = Field(min_length=1, max_length=64)
    type: Literal["composite", "formula"]
    label: str = Field(min_length=1, max_length=120)
    weight: float = Field(default=0.0, ge=0.0, le=10000.0)
    sort_dir: Literal["DESC", "ASC", "SUM"] = "DESC"
    rank_type: Literal["higher", "lower", "boolean"] = "higher"
    scope: Literal["universe", "region", "country"] = "universe"
    formula: str = Field(default="", max_length=1000)
    description: str = Field(default="", max_length=500)
    children: list[RankingTreeNodeDTO] = Field(default_factory=list)


RankingTreeNodeDTO.model_rebuild()


class RankingSystemSpecDTO(BaseModel):
    category: str = Field(default="Unclassified", max_length=64)
    ranking_method: Literal[
        "percentile_na_neutral",
        "percentile_na_negative",
        "percentile_excl_na",
    ] = "percentile_na_neutral"
    currency: Literal["USD"] = "USD"
    root: RankingTreeNodeDTO


class SaveRankingSystemRequest(BaseModel):
    rank_id: str = Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    name: str = Field(min_length=1, max_length=120)
    target_asset_type: str = Field(default="COUNTRY_ETF", max_length=32)
    spec: RankingSystemSpecDTO


class ValidateFormulaRequest(BaseModel):
    formula: str = Field(min_length=1, max_length=1000)


def _validate_tree_node(node: RankingTreeNodeDTO, depth: int = 0) -> None:
    if depth > 10:
        raise ValueError("Ranking system tree exceeds maximum nesting depth of 10")
    if node.type == "formula":
        expr = node.formula.strip()
        if not expr:
            raise ValueError(f"Formula node '{node.label}' cannot have an empty formula")
        try:
            PARSER.parse(expr)
        except LarkError as ex:
            raise ValueError(f"Invalid formula in '{node.label}': {ex}")
    for child in node.children:
        _validate_tree_node(child, depth + 1)


class ScreenConfigDTO(BaseModel):
    universe_id: str = Field(default="COUNTRY_ETFS_ALL", min_length=1, max_length=64)
    benchmark: str = Field(default="ACWI", min_length=1, max_length=16)
    currency: Literal["USD"] = "USD"
    method: Literal["Long"] = "Long"
    max_stocks: int = Field(default=0, ge=0, le=1000)
    rules: list[RuleDTO] = Field(default_factory=list)
    ranking: RankingDTO = Field(default_factory=RankingDTO)


class RunScreenRequest(BaseModel):
    config: ScreenConfigDTO
    as_of: str


class RunBacktestRequest(BaseModel):
    config: ScreenConfigDTO
    start_date: str
    end_date: str
    rebalance_freq: Literal["1D", "1W", "2W", "3W", "4W", "6W", "8W", "13W", "26W", "52W"] = "4W"
    slippage_pct: float = Field(default=0.25, ge=0.0, le=20.0)
    price_mode: Literal["hl2c", "next_open", "next_close", "hl_avg"] = "hl2c"
    long_weight_pct: float = Field(default=100.0, gt=0.0, le=500.0)
    max_pos_pct: float = Field(default=0.0, ge=0.0, le=100.0)
    rank_tolerance: float = Field(default=0.0, ge=0.0, le=100.0)
    carry_cost_pct: float = Field(default=1.5, ge=0.0, le=50.0)
    risk_period: Literal["monthly", "weekly", "daily"] = "monthly"


class SaveScreenRequest(BaseModel):
    screen_id: str = Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    name: str = Field(min_length=1, max_length=120)
    description: str = Field(default="", max_length=500)
    config: ScreenConfigDTO


def _to_engine_screen_cfg(dto: ScreenConfigDTO) -> ScreenConfig:
    return ScreenConfig(
        universe_id=dto.universe_id,
        benchmark=dto.benchmark,
        max_stocks=dto.max_stocks,
        rules=[RuleItem(expr=r.expr, enabled=r.enabled) for r in dto.rules],
        ranking=RankingSpec(
            mode=dto.ranking.mode,
            formula=dto.ranking.formula,
            factors=[f.model_dump() for f in dto.ranking.factors],
            ranking_system_id=dto.ranking.ranking_system_id,
            sort_dir=dto.ranking.sort_dir,
            sort_style=dto.ranking.sort_style,
            na_mode=dto.ranking.na_mode,
        ),
    )


def _sanitize_nested(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _sanitize_nested(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_nested(v) for v in obj]
    if obj is None:
        return None
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        fv = float(obj)
        return None if (math.isnan(fv) or math.isinf(fv)) else fv
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    try:
        if pd.isna(obj):
            return None
    except (TypeError, ValueError):
        pass
    return obj


REFERENCE_ITEMS = [
    {"category": "Macro / Rates & Yields", "name": "Yield10Y", "syntax": "Yield10Y", "desc": "10-Year Long-Term Government Bond Yield (%) [Grade 1].", "example": "Yield10Y > 3.5"},
    {"category": "Macro / Rates & Yields", "name": "Yield3M", "syntax": "Yield3M", "desc": "3-Month Interbank / Money Market Rate (%) [Grade 1].", "example": "Yield3M < 4.0"},
    {"category": "Macro / Rates & Yields", "name": "YieldCurve", "syntax": "YieldCurve", "desc": "10Y minus 3M Yield Curve Slope (percentage points).", "example": "YieldCurve > 0"},
    {"category": "Macro / Rates & Yields", "name": "RealYield10Y", "syntax": "RealYield10Y", "desc": "Real 10-Year Sovereign Bond Yield: Yield10Y - CPI_YoY (%).", "example": "RealYield10Y > 1.5"},
    {"category": "Macro / Rates & Yields", "name": "SpreadToUS10Y", "syntax": "SpreadToUS10Y", "desc": "Country 10Y Government Yield minus US 10Y Treasury Yield (%).", "example": "SpreadToUS10Y > 0"},
    {"category": "Macro / Growth & External", "name": "GDP_YoY", "syntax": "GDP_YoY", "desc": "Real GDP YoY Growth % (PiT Vintage from DF_STES_REVISIONS) [Grade 1].", "example": "GDP_YoY > 2.0"},
    {"category": "Macro / Growth & External", "name": "GDP_QoQ", "syntax": "GDP_QoQ", "desc": "Real GDP QoQ Growth % (PiT Vintage from DF_STES_REVISIONS) [Grade 1].", "example": "GDP_QoQ > 0.5"},
    {"category": "Macro / Growth & External", "name": "OECD_CLI", "syntax": "OECD_CLI", "desc": "Composite Leading Indicator (PiT Vintage, 100 = trend).", "example": "OECD_CLI > 100"},
    {"category": "Macro / Growth & External", "name": "IndProd_YoY", "syntax": "IndProd_YoY", "desc": "Industrial Production YoY % (PiT Vintage, 20/20 countries) [Grade 1].", "example": "IndProd_YoY > 0"},
    {"category": "Macro / Growth & External", "name": "CurrAcct%GDP", "syntax": "CurrAcct%GDP", "desc": "Current Account Balance as % of Nominal GDP (PiT Vintage, 20/20) [Grade 1].", "example": "CurrAcct%GDP > 0"},
    {"category": "Macro / Inflation & Labor", "name": "CPI_YoY", "syntax": "CPI_YoY", "desc": "Headline CPI Inflation YoY % (PiT Vintages for 17 countries, Grade 2 fallback for CHL/JPN/MEX).", "example": "CPI_YoY < 3.5"},
    {"category": "Macro / Inflation & Labor", "name": "UnempRate", "syntax": "UnempRate", "desc": "Unemployment Rate % (PiT Vintage, 20/20 countries) [Grade 1].", "example": "UnempRate < 6.0"},
    {"category": "Macro / PiT & Out-of-Sample", "name": "Macro", "syntax": 'Macro("indicator", offset)', "desc": "PiT macro value N releases ago (offset=0 is latest available on Rank Dt).", "example": 'Macro("CPI_YoY", 0) < Macro("CPI_YoY", 3)'},
    {"category": "Macro / PiT & Out-of-Sample", "name": "MacroZ", "syntax": 'MacroZ("indicator" [, min_obs=12, clip=4.0])', "desc": "Expanding out-of-sample robust MAD Z-score vs. country's own history <= Rank Dt.", "example": 'MacroZ("Yield10Y", 24) > 0.5'},
    {"category": "Macro / PiT & Out-of-Sample", "name": "MacroLag", "syntax": 'MacroLag("indicator")', "desc": "Days elapsed between latest available obs_date and Rank Dt.", "example": 'MacroLag("CPI_YoY") < 120'},
    {"category": "Macro / PiT & Out-of-Sample", "name": "MacroGrading", "syntax": 'MacroGrading("indicator")', "desc": "Data quality grade (1 = True Vintage / Unrevised, 2 = Lagged Fallback).", "example": 'MacroGrading("CPI_YoY") = 1'},
    {"category": "Technical / Price & Moving Avg", "name": "Close", "syntax": "Close(bars)", "desc": "Dividend/split-adjusted close `bars` trading days ago.", "example": "Close(0) > Close(60)"},
    {"category": "Technical / Price & Moving Avg", "name": "SMA", "syntax": "SMA(bars [, offset])", "desc": "Simple Moving Average over `bars` trading days.", "example": "Close(0) > SMA(200)"},
    {"category": "Technical / Price & Moving Avg", "name": "RSI", "syntax": "RSI(bars [, offset])", "desc": "Welles Wilder Relative Strength Index (0-100).", "example": "RSI(14) < 70"},
    {"category": "Technical / Performance & Yield", "name": "Ret%Chg", "syntax": "Ret%Chg(bars [, offset])", "desc": "Total return (%) including dividends over `bars` trading days.", "example": "Ret%Chg(125) > 0"},
    {"category": "Technical / Performance & Yield", "name": "Ret4W%Chg / Ret6M%Chg / Ret1Y%Chg", "syntax": "Ret6M%Chg", "desc": "Prebuilt total return shortcuts (20d, 125d, 252d).", "example": "Ret6M%Chg > 5"},
    {"category": "Technical / Performance & Yield", "name": "AvgDailyTot", "syntax": "AvgDailyTot(bars)", "desc": "Average daily dollar liquidity (Price * Volume).", "example": "AvgDailyTot(20) > 5000000"},
    {"category": "Technical / Performance & Yield", "name": "Yield", "syntax": "Yield", "desc": "Trailing 12-month ETF dividend distribution yield (%).", "example": "Yield > 2.0"},
    {"category": "Ranking & Logic", "name": "FRank", "syntax": 'FRank("formula" [, #All|#Region|#Country, #DESC|#ASC, #InclNA|#NANeutral, #Top|#Neutral])', "desc": "Cross-sectional percentile rank (0-100) across the universe or region.", "example": 'FRank("RealYield10Y", #Region, #DESC) > 50'},
    {"category": "Ranking & Logic", "name": "Bound", "syntax": "Bound(expr, min, max)", "desc": "Winsorizes / clips values between min and max.", "example": "Bound(RealYield10Y, -2, 5)"},
    {"category": "Ranking & Logic", "name": "ShowVar", "syntax": "ShowVar(@var, expr)", "desc": "Assigns `@var` and adds it as a column in Screen Results.", "example": "ShowVar(@Curve, YieldCurve)"},
    {"category": "Ranking & Logic", "name": "SetVar", "syntax": "SetVar(@var, expr)", "desc": "Assigns `@var` silently without adding a column.", "example": "SetVar(@Spread, Yield10Y - 2.0)"},
    {"category": "Ranking & Logic", "name": "Eval", "syntax": "Eval(cond, expr_true, expr_false)", "desc": "Conditional if-then-else expression.", "example": "Eval(RealYield10Y = NA, YieldCurve > 1, RealYield10Y > 1)"},
    {"category": "Ranking & Logic", "name": "IsNA", "syntax": "IsNA(expr, fallback)", "desc": "Replaces NA values with `fallback`.", "example": "IsNA(OECD_CLI, 100) >= 100"},
]


@app.get("/api/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/api/metadata")
def metadata() -> dict:
    return repo.get_universes_and_benchmarks()


@app.get("/api/reference")
def reference() -> list[dict]:
    return REFERENCE_ITEMS


@app.get("/api/screens")
def list_screens() -> list[dict]:
    return repo.list_screens()


@app.get("/api/screens/{screen_id}")
def get_screen(screen_id: str) -> dict:
    item = repo.get_screen(screen_id)
    if not item:
        raise HTTPException(status_code=404, detail="Screen not found")
    return item


@app.post("/api/screens")
def save_screen(req: SaveScreenRequest) -> dict:
    return repo.save_screen(
        screen_id=req.screen_id.strip(),
        name=req.name.strip(),
        description=req.description,
        config=req.config.model_dump(),
    )


@app.get("/api/ranking-systems")
def list_ranking_systems() -> list[dict]:
    return repo.list_ranking_systems()


@app.get("/api/ranking-systems/{rank_id}")
def get_ranking_system(rank_id: str) -> dict:
    item = repo.get_ranking_system(rank_id)
    if not item:
        raise HTTPException(status_code=404, detail="Ranking system not found")
    return item


@app.post("/api/ranking-systems")
def save_ranking_system(req: SaveRankingSystemRequest) -> dict:
    try:
        if req.spec.root.type != "composite":
            raise ValueError("Root node of a ranking system must be a composite")
        _validate_tree_node(req.spec.root)
    except ValueError as ex:
        raise HTTPException(status_code=400, detail=str(ex))
    return repo.save_ranking_system(
        rank_id=req.rank_id.strip(),
        name=req.name.strip(),
        target_asset_type=req.target_asset_type,
        spec=req.spec.model_dump(),
    )


@app.delete("/api/ranking-systems/{rank_id}")
def delete_ranking_system(rank_id: str) -> dict:
    deleted = repo.delete_ranking_system(rank_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Ranking system not found")
    return {"deleted": True, "rank_id": rank_id}


@app.post("/api/ranking-systems/validate-formula")
def validate_ranking_formula(req: ValidateFormulaRequest) -> dict:
    try:
        PARSER.parse(req.formula.strip())
        return {"valid": True, "error": None}
    except LarkError as ex:
        return {"valid": False, "error": str(ex)}


@app.post("/api/screen/run")
def api_run_screen(req: RunScreenRequest) -> dict:
    try:
        as_of_dt = date.fromisoformat(req.as_of)
        cfg = _to_engine_screen_cfg(req.config)
        res = run_screen(repo, cfg, as_of=as_of_dt)
        rows_df = res.rows[res.columns] if (not res.rows.empty and res.columns) else pd.DataFrame()
        return _sanitize_nested({
            "rank_dt": res.rank_dt.isoformat(),
            "total_universe": res.total_universe,
            "funnel": res.funnel,
            "columns": res.columns,
            "rows": rows_df.to_dict(orient="records"),
        })
    except (LarkError, NotImplementedError, ValueError) as ex:
        raise HTTPException(status_code=400, detail=f"Screen error: {ex}")
    except Exception:
        logger.exception("Unhandled error in /api/screen/run")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/api/backtest/run")
def api_run_backtest(req: RunBacktestRequest) -> dict:
    try:
        start_dt = date.fromisoformat(req.start_date)
        end_dt = date.fromisoformat(req.end_date)
        if end_dt <= start_dt:
            raise ValueError("End date must be after start date")

        bt_cfg = BacktestConfig(
            screen=_to_engine_screen_cfg(req.config),
            start_date=start_dt,
            end_date=end_dt,
            rebalance_freq=req.rebalance_freq,
            slippage_pct=req.slippage_pct,
            price_mode=req.price_mode,
            long_weight_pct=req.long_weight_pct,
            max_pos_pct=req.max_pos_pct,
            rank_tolerance=req.rank_tolerance,
            carry_cost_pct=req.carry_cost_pct,
            risk_period=req.risk_period,
        )
        res = run_backtest(repo, bt_cfg)
        return _sanitize_nested({
            "statistics": res.statistics,
            "chart_series": res.chart_series,
            "periods": res.periods,
            "factor_columns": res.factor_columns,
        })
    except (LarkError, NotImplementedError, ValueError) as ex:
        raise HTTPException(status_code=400, detail=f"Backtest error: {ex}")
    except Exception:
        logger.exception("Unhandled error in /api/backtest/run")
        raise HTTPException(status_code=500, detail="Internal server error")