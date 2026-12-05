from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any
import pandas as pd

from backend.db.repository import DataRepository


@dataclass
class PreloadedData:
    memberships_df: pd.DataFrame
    instruments_df: pd.DataFrame
    prices_panel: pd.DataFrame
    macro_panel: pd.DataFrame
    ranking_system_spec: dict[str, Any] | None = None


@dataclass
class EvaluationContext:
    repo: DataRepository
    rank_dt: date
    universe_id: str = "COUNTRY_ETFS_ALL"
    benchmark_ticker: str = "ACWI"
    preloaded: PreloadedData | None = None

    active_tickers: list[str] = field(default_factory=list)
    instruments_df: pd.DataFrame = field(default_factory=pd.DataFrame)
    prices_panel: pd.DataFrame = field(default_factory=pd.DataFrame)
    macro_panel: pd.DataFrame = field(default_factory=pd.DataFrame)

    data: pd.DataFrame = field(default_factory=pd.DataFrame)
    variables: dict[str, Any] = field(default_factory=dict)
    referenced_columns: list[str] = field(default_factory=list)

    def initialize(self) -> EvaluationContext:
        lookback_start = self.rank_dt - timedelta(days=900)

        if self.preloaded is not None:
            m = self.preloaded.memberships_df
            active_mask = (m["effective_from"] <= self.rank_dt) & m["effective_to"].apply(
                lambda d: d is None or pd.isna(d) or d >= self.rank_dt
            )
            self.active_tickers = sorted(m.loc[active_mask, "ticker"].unique().tolist())
            all_tickers = list(dict.fromkeys([*self.active_tickers, self.benchmark_ticker, "SPY"]))

            self.instruments_df = self.preloaded.instruments_df[
                self.preloaded.instruments_df["ticker"].isin(all_tickers)
            ].copy()

            p = self.preloaded.prices_panel
            self.prices_panel = p[
                p["ticker"].isin(all_tickers)
                & (p["date"] >= lookback_start)
                & (p["date"] <= self.rank_dt)
            ].copy()

            mp = self.preloaded.macro_panel
            raw_macro = mp[mp["available_date"] <= self.rank_dt].copy() if not mp.empty else mp
        else:
            self.active_tickers = self.repo.get_active_universe_tickers(self.rank_dt, self.universe_id)
            all_tickers = list(dict.fromkeys([*self.active_tickers, self.benchmark_ticker, "SPY"]))
            self.instruments_df = self.repo.load_instruments(all_tickers)
            self.prices_panel = self.repo.load_prices(all_tickers, lookback_start, self.rank_dt)

            countries = self.instruments_df["country_code"].dropna().unique().tolist()
            if "USA" not in countries:
                countries.append("USA")
            raw_macro = self.repo.load_macro_pit(countries, self.rank_dt)

        if not raw_macro.empty:
            if "grading" not in raw_macro.columns:
                raw_macro["grading"] = 2
            # Sort ascending by obs_date, available_date, descending grading (so Grade 1 beats Grade 2 last)
            self.macro_panel = (
                raw_macro.sort_values(
                    ["country_code", "indicator", "obs_date", "available_date", "grading"],
                    ascending=[True, True, True, True, False],
                )
                .drop_duplicates(subset=["country_code", "indicator", "obs_date"], keep="last")
                .reset_index(drop=True)
            )
        else:
            self.macro_panel = raw_macro

        active_meta = self.instruments_df[self.instruments_df["ticker"].isin(self.active_tickers)].copy()
        if not self.prices_panel.empty:
            latest_prices = (
                self.prices_panel[self.prices_panel["ticker"].isin(self.active_tickers)]
                .sort_values("date")
                .groupby("ticker", as_index=False)
                .last()
            )
            base = active_meta.merge(
                latest_prices[["ticker", "close", "adj_close", "date"]],
                on="ticker",
                how="left",
            )
        else:
            base = active_meta.copy()
            base["close"] = float("nan")
            base["adj_close"] = float("nan")
            base["date"] = None

        base = base.rename(columns={"close": "Price", "date": "PriceDate"}).reset_index(drop=True)
        base["Last"] = base["Price"]
        self.data = base
        return self