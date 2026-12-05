from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Iterator, Protocol

import duckdb
import pandas as pd

from backend.config import DB_PATH

SCHEMA_FILE = Path(__file__).resolve().parent / "schema.sql"
_DUCKDB_LOCK = threading.RLock()


def _normalize_date_cols(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    if df.empty:
        return df
    for c in cols:
        if c in df.columns:
            parsed = pd.to_datetime(df[c], errors="coerce").dt.date
            df[c] = parsed.where(pd.notna(parsed), None)
    return df


class DataRepository(Protocol):
    def init_schema(self) -> None: ...
    def upsert_instruments(self, rows: list[dict]) -> None: ...
    def upsert_universe_membership(self, rows: list[dict]) -> None: ...
    def get_active_universe_tickers(self, as_of: date, universe_id: str) -> list[str]: ...
    def get_country_codes(self, asset_type: str = "COUNTRY_ETF") -> list[str]: ...
    def get_last_price_date(self, ticker: str) -> date | None: ...
    def upsert_prices(self, ticker: str, df: pd.DataFrame) -> int: ...
    def load_prices(self, tickers: list[str], start_date: date, end_date: date) -> pd.DataFrame: ...
    def load_instruments(self, tickers: list[str]) -> pd.DataFrame: ...
    def load_universe_memberships(self, universe_id: str) -> pd.DataFrame: ...
    def delete_series_indicator(self, indicator: str) -> int: ...
    def clear_all_series_pit(self) -> int: ...
    def insert_revision_vintages(self, df: pd.DataFrame) -> int: ...
    def upsert_series_pit(self, df: pd.DataFrame, live_mode: bool = False) -> int: ...
    def load_macro_pit(self, countries: list[str], as_of: date) -> pd.DataFrame: ...
    def get_price_coverage_summary(self) -> pd.DataFrame: ...
    def get_series_coverage_summary(self) -> pd.DataFrame: ...
    def get_universes_and_benchmarks(self) -> dict: ...
    def list_screens(self) -> list[dict]: ...
    def get_screen(self, screen_id: str) -> dict | None: ...
    def save_screen(self, screen_id: str, name: str, description: str, config: dict) -> dict: ...
    def list_ranking_systems(self) -> list[dict]: ...
    def get_ranking_system(self, rank_id: str) -> dict | None: ...
    def save_ranking_system(self, rank_id: str, name: str, target_asset_type: str, spec: dict) -> dict: ...
    def delete_ranking_system(self, rank_id: str) -> bool: ...


class DuckDBRepository:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = db_path

    @contextmanager
    def _conn(self, read_only: bool = False) -> Iterator[duckdb.DuckDBPyConnection]:
        with _DUCKDB_LOCK:
            con = duckdb.connect(str(self.db_path), read_only=read_only)
            try:
                yield con
            finally:
                con.close()

    def init_schema(self) -> None:
        sql = SCHEMA_FILE.read_text(encoding="utf-8")
        with self._conn(read_only=False) as con:
            con.execute(sql)
            con.execute("ALTER TABLE series_pit ADD COLUMN IF NOT EXISTS grading INTEGER DEFAULT 2")
            count = con.execute("SELECT COUNT(*) FROM saved_screens").fetchone()[0]
            if count == 0:
                starter_config = {
                    "universe_id": "COUNTRY_ETFS_ALL",
                    "benchmark": "ACWI",
                    "currency": "USD",
                    "method": "Long",
                    "max_stocks": 5,
                    "ranking": {
                        "mode": "quick",
                        "formula": "RealYield10Y",
                        "sort_dir": "DESC",
                        "na_mode": "incl_na",
                        "sort_style": "top",
                        "factors": [],
                    },
                    "rules": [
                        {"enabled": True, "expr": "Close(0) > SMA(200)"},
                        {"enabled": True, "expr": "RealYield10Y > -1.0"},
                    ],
                    "sleeves": [],
                }
                con.execute(
                    """
                    INSERT INTO saved_screens (screen_id, name, description, config_json)
                    VALUES (?, ?, ?, ?)
                    """,
                    [
                        "default-country-macro",
                        "Global Country ETF Screen",
                        "Starter Country ETF Macro Screen",
                        json.dumps(starter_config, indent=2),
                    ],
                )

            rs_count = con.execute("SELECT COUNT(*) FROM ranking_systems").fetchone()[0]
            if rs_count == 0:
                starter_spec = {
                    "category": "Unclassified",
                    "ranking_method": "percentile_na_neutral",
                    "currency": "USD",
                    "root": {
                        "id": "root",
                        "type": "composite",
                        "label": "Global Macro & Momentum",
                        "weight": 100.0,
                        "sort_dir": "DESC",
                        "children": [
                            {
                                "id": "comp-macro",
                                "type": "composite",
                                "label": "Macro Carry & Valuation",
                                "weight": 60.0,
                                "sort_dir": "DESC",
                                "children": [
                                    {
                                        "id": "node-realy10",
                                        "type": "formula",
                                        "label": "Real 10Y Yield",
                                        "weight": 60.0,
                                        "rank_type": "higher",
                                        "scope": "universe",
                                        "formula": "RealYield10Y",
                                        "description": "10Y Sovereign Yield minus Headline CPI YoY",
                                    },
                                    {
                                        "id": "node-curve",
                                        "type": "formula",
                                        "label": "Yield Curve Slope",
                                        "weight": 40.0,
                                        "rank_type": "higher",
                                        "scope": "universe",
                                        "formula": "YieldCurve",
                                        "description": "10Y minus 3M Yield Curve Spread",
                                    },
                                ],
                            },
                            {
                                "id": "comp-tech",
                                "type": "composite",
                                "label": "Trend & Momentum",
                                "weight": 40.0,
                                "sort_dir": "DESC",
                                "children": [
                                    {
                                        "id": "node-mom6m",
                                        "type": "formula",
                                        "label": "6M Total Return",
                                        "weight": 70.0,
                                        "rank_type": "higher",
                                        "scope": "universe",
                                        "formula": "Ret6M%Chg",
                                        "description": "125-trading-day total return",
                                    },
                                    {
                                        "id": "node-sma200",
                                        "type": "formula",
                                        "label": "Above 200d SMA",
                                        "weight": 30.0,
                                        "rank_type": "boolean",
                                        "scope": "universe",
                                        "formula": "Close(0) > SMA(200)",
                                        "description": "Long-term trend filter",
                                    },
                                ],
                            },
                        ],
                    },
                }
                con.execute(
                    """
                    INSERT INTO ranking_systems (rank_id, name, target_asset_type, spec_json)
                    VALUES (?, ?, ?, ?)
                    """,
                    [
                        "global-macro-momentum",
                        "Global Macro & Momentum",
                        "COUNTRY_ETF",
                        json.dumps(starter_spec, indent=2),
                    ],
                )

    def upsert_instruments(self, rows: list[dict]) -> None:
        if not rows:
            return
        with self._conn(read_only=False) as con:
            con.execute("BEGIN TRANSACTION")
            try:
                for r in rows:
                    con.execute(
                        """
                        INSERT OR REPLACE INTO instruments (
                            ticker, name, asset_type, family, country_code,
                            region, currency_code, commodity_code,
                            sector_code, industry_code, is_benchmark, cik
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        [
                            r["ticker"],
                            r["name"],
                            r["asset_type"],
                            r.get("family"),
                            r.get("country_code"),
                            r.get("region"),
                            r.get("currency_code"),
                            r.get("commodity_code"),
                            r.get("sector_code"),
                            r.get("industry_code"),
                            r.get("is_benchmark", False),
                            r.get("cik"),
                        ],
                    )
                con.execute("COMMIT")
            except Exception:
                con.execute("ROLLBACK")
                raise

    def upsert_universe_membership(self, rows: list[dict]) -> None:
        if not rows:
            return
        with self._conn(read_only=False) as con:
            con.execute("BEGIN TRANSACTION")
            try:
                for r in rows:
                    con.execute(
                        """
                        INSERT OR REPLACE INTO universe_membership (
                            universe_id, ticker, effective_from, effective_to
                        )
                        VALUES (?, ?, CAST(? AS DATE), CAST(? AS DATE))
                        """,
                        [
                            r["universe_id"],
                            r["ticker"],
                            r["effective_from"],
                            r.get("effective_to"),
                        ],
                    )
                con.execute("COMMIT")
            except Exception:
                con.execute("ROLLBACK")
                raise

    def get_active_universe_tickers(self, as_of: date, universe_id: str) -> list[str]:
        if not self.db_path.exists():
            return []
        with self._conn(read_only=True) as con:
            rows = con.execute(
                """
                SELECT ticker
                FROM universe_membership
                WHERE universe_id = ?
                  AND effective_from <= ?
                  AND (effective_to IS NULL OR effective_to >= ?)
                ORDER BY ticker
                """,
                [universe_id, as_of, as_of],
            ).fetchall()
        return [r[0] for r in rows]

    def get_country_codes(self, asset_type: str = "COUNTRY_ETF") -> list[str]:
        if not self.db_path.exists():
            return []
        query = """
            SELECT DISTINCT country_code
            FROM instruments
            WHERE asset_type = ? AND country_code IS NOT NULL
            ORDER BY country_code
        """
        with self._conn(read_only=True) as con:
            rows = con.execute(query, [asset_type]).fetchall()
        return [r[0] for r in rows]

    def get_last_price_date(self, ticker: str) -> date | None:
        if not self.db_path.exists():
            return None
        with self._conn(read_only=True) as con:
            row = con.execute(
                "SELECT MAX(date) FROM prices_eod WHERE ticker = ?",
                [ticker],
            ).fetchone()
        return row[0] if row and row[0] is not None else None

    def upsert_prices(self, ticker: str, df: pd.DataFrame) -> int:
        if df.empty:
            return 0
        df = df.drop_duplicates(subset=["ticker", "date"], keep="last").copy()
        min_dt = df["date"].min()
        max_dt = df["date"].max()

        with self._conn(read_only=False) as con:
            con.execute("BEGIN TRANSACTION")
            try:
                con.register("tmp_prices", df)
                con.execute(
                    "DELETE FROM prices_eod WHERE ticker = ? AND date >= ? AND date <= ?",
                    [ticker, min_dt, max_dt],
                )
                con.execute(
                    """
                    INSERT INTO prices_eod (
                        ticker, date, open, high, low, close, volume,
                        adj_open, adj_high, adj_low, adj_close, adj_volume,
                        div_cash, split_factor
                    )
                    SELECT
                        ticker, date, open, high, low, close, volume,
                        adj_open, adj_high, adj_low, adj_close, adj_volume,
                        div_cash, split_factor
                    FROM tmp_prices
                    """
                )
                con.unregister("tmp_prices")
                con.execute("COMMIT")
            except Exception:
                con.execute("ROLLBACK")
                raise
        return len(df)

    def load_prices(
        self,
        tickers: list[str],
        start_date: date,
        end_date: date,
    ) -> pd.DataFrame:
        if not tickers or not self.db_path.exists():
            return pd.DataFrame()
        placeholders = ", ".join(["?"] * len(tickers))
        query = f"""
            SELECT
                ticker, date, open, high, low, close, volume,
                adj_open, adj_high, adj_low, adj_close, adj_volume,
                div_cash, split_factor
            FROM prices_eod
            WHERE ticker IN ({placeholders})
              AND date >= ?
              AND date <= ?
            ORDER BY ticker, date
        """
        with self._conn(read_only=True) as con:
            df = con.execute(query, [*tickers, start_date, end_date]).df()
        return _normalize_date_cols(df, ["date"])

    def load_instruments(self, tickers: list[str]) -> pd.DataFrame:
        if not tickers or not self.db_path.exists():
            return pd.DataFrame()
        placeholders = ", ".join(["?"] * len(tickers))
        query = f"""
            SELECT ticker, name, asset_type, family, country_code, region, currency_code
            FROM instruments
            WHERE ticker IN ({placeholders})
        """
        with self._conn(read_only=True) as con:
            return con.execute(query, tickers).df()

    def load_universe_memberships(self, universe_id: str) -> pd.DataFrame:
        if not self.db_path.exists():
            return pd.DataFrame()
        query = """
            SELECT ticker, effective_from, effective_to
            FROM universe_membership
            WHERE universe_id = ?
            ORDER BY ticker, effective_from
        """
        with self._conn(read_only=True) as con:
            df = con.execute(query, [universe_id]).df()
        return _normalize_date_cols(df, ["effective_from", "effective_to"])

    def delete_series_indicator(self, indicator: str) -> int:
        if not self.db_path.exists():
            return 0
        with self._conn(read_only=False) as con:
            con.execute("BEGIN TRANSACTION")
            try:
                cnt = con.execute(
                    "SELECT COUNT(*) FROM series_pit WHERE indicator = ?",
                    [indicator],
                ).fetchone()[0]
                con.execute("DELETE FROM series_pit WHERE indicator = ?", [indicator])
                con.execute("COMMIT")
            except Exception:
                con.execute("ROLLBACK")
                raise
        return int(cnt)

    def clear_all_series_pit(self) -> int:
        if not self.db_path.exists():
            return 0
        with self._conn(read_only=False) as con:
            con.execute("BEGIN TRANSACTION")
            try:
                cnt = con.execute("SELECT COUNT(*) FROM series_pit").fetchone()[0]
                con.execute("DELETE FROM series_pit")
                con.execute("COMMIT")
            except Exception:
                con.execute("ROLLBACK")
                raise
        return int(cnt)

    def insert_revision_vintages(self, df: pd.DataFrame, tol: float = 1e-4) -> int:
        if df.empty:
            return 0
        incoming = df.copy()
        if "grading" not in incoming.columns:
            incoming["grading"] = 1

        cols = [
            "entity_type", "entity_id", "indicator", "obs_date", "available_date",
            "value", "frequency", "source", "source_series_id", "grading",
        ]
        incoming = (
            incoming[cols]
            .sort_values(["entity_type", "entity_id", "indicator", "obs_date", "available_date"])
            .drop_duplicates(subset=["entity_type", "entity_id", "indicator", "obs_date", "available_date"], keep="last")
        )

        indicators = incoming["indicator"].unique().tolist()
        placeholders = ", ".join(["?"] * len(indicators))

        with self._conn(read_only=False) as con:
            existing = con.execute(
                f"""
                WITH ranked AS (
                    SELECT
                        entity_type, entity_id, indicator, obs_date, available_date, value,
                        ROW_NUMBER() OVER (
                            PARTITION BY entity_type, entity_id, indicator, obs_date
                            ORDER BY available_date DESC
                        ) AS rn
                    FROM series_pit
                    WHERE indicator IN ({placeholders}) AND COALESCE(grading, 2) = 1
                )
                SELECT entity_type, entity_id, indicator, obs_date, available_date AS last_avail, value AS last_val
                FROM ranked
                WHERE rn = 1
                """,
                indicators,
            ).df()
            existing = _normalize_date_cols(existing, ["obs_date", "last_avail"])

            existing_map: dict[tuple, tuple[date, float]] = {}
            if not existing.empty:
                for r in existing.itertuples(index=False):
                    existing_map[(r.entity_type, r.entity_id, r.indicator, r.obs_date)] = (
                        r.last_avail,
                        float(r.last_val),
                    )

            filtered_rows: list[dict] = []
            for key, grp in incoming.groupby(["entity_type", "entity_id", "indicator", "obs_date"], sort=False):
                prev_entry = existing_map.get(key)
                last_avail = prev_entry[0] if prev_entry else None
                last_val = prev_entry[1] if prev_entry else None

                for row in grp.itertuples(index=False):
                    if last_avail is not None and row.available_date < last_avail:
                        continue
                    if last_val is not None and abs(float(row.value) - last_val) <= tol:
                        continue
                    filtered_rows.append({
                        "entity_type": row.entity_type,
                        "entity_id": row.entity_id,
                        "indicator": row.indicator,
                        "obs_date": row.obs_date,
                        "available_date": row.available_date,
                        "value": float(row.value),
                        "frequency": row.frequency,
                        "source": row.source,
                        "source_series_id": row.source_series_id,
                        "grading": int(row.grading),
                    })
                    last_avail = row.available_date
                    last_val = float(row.value)

            pairs_df = incoming[["entity_type", "entity_id", "indicator"]].drop_duplicates()

            con.execute("BEGIN TRANSACTION")
            try:
                con.register("tmp_pairs", pairs_df)
                con.execute(
                    """
                    DELETE FROM series_pit
                    WHERE COALESCE(grading, 2) = 2
                      AND (entity_type, entity_id, indicator) IN (
                          SELECT entity_type, entity_id, indicator FROM tmp_pairs
                      )
                    """
                )
                con.unregister("tmp_pairs")

                if filtered_rows:
                    to_insert = pd.DataFrame(filtered_rows)
                    con.register("tmp_rev", to_insert)
                    con.execute(
                        """
                        DELETE FROM series_pit
                        WHERE (entity_type, entity_id, indicator, obs_date, available_date) IN (
                            SELECT entity_type, entity_id, indicator, obs_date, available_date
                            FROM tmp_rev
                        )
                        """
                    )
                    con.execute(
                        """
                        INSERT INTO series_pit (
                            entity_type, entity_id, indicator, obs_date, available_date,
                            value, frequency, source, source_series_id, grading
                        )
                        SELECT
                            entity_type, entity_id, indicator, obs_date, available_date,
                            value, frequency, source, source_series_id, grading
                        FROM tmp_rev
                        """
                    )
                    con.unregister("tmp_rev")
                con.execute("COMMIT")
            except Exception:
                con.execute("ROLLBACK")
                raise

        return len(filtered_rows)

    def upsert_series_pit(self, df: pd.DataFrame, live_mode: bool = False) -> int:
        if df.empty:
            return 0

        today = date.today()
        incoming = df.copy()
        if "grading" not in incoming.columns:
            incoming["grading"] = 2

        indicators = incoming["indicator"].unique().tolist()
        placeholders = ", ".join(["?"] * len(indicators))

        with self._conn(read_only=False) as con:
            existing = con.execute(
                f"""
                WITH ranked AS (
                    SELECT
                        entity_type, entity_id, indicator, obs_date, value,
                        COALESCE(grading, 2) AS grading,
                        ROW_NUMBER() OVER (
                            PARTITION BY entity_type, entity_id, indicator, obs_date
                            ORDER BY available_date DESC, COALESCE(grading, 2) ASC
                        ) AS rn
                    FROM series_pit
                    WHERE indicator IN ({placeholders})
                )
                SELECT entity_type, entity_id, indicator, obs_date, value AS old_value, grading AS old_grading
                FROM ranked
                WHERE rn = 1
                """,
                indicators,
            ).df()
            existing = _normalize_date_cols(existing, ["obs_date"])

            if not existing.empty:
                merged = incoming.merge(
                    existing,
                    on=["entity_type", "entity_id", "indicator", "obs_date"],
                    how="left",
                )
                is_new = merged["old_value"].isna()
                # Never let a Grade-2 fallback revise/shadow an existing Grade-1 vintage
                allow_revise = ~(
                    (merged["old_grading"] == 1) & (merged["grading"].astype(int) >= 2)
                )
                is_revised = (~is_new) & allow_revise & ((merged["value"] - merged["old_value"]).abs() > 1e-6)

                to_insert = merged[is_new | is_revised].copy()
                if to_insert.empty:
                    return 0

                rev_mask = to_insert["old_value"].notna()
                to_insert.loc[rev_mask, "available_date"] = to_insert.loc[rev_mask, "available_date"].apply(
                    lambda d: max(d, today) if d is not None else today
                )
                to_insert.loc[rev_mask, "grading"] = 1

                if live_mode:
                    # Only treat newly detected releases within 45 days as live-observed today
                    new_live_mask = to_insert["old_value"].isna() & to_insert["obs_date"].apply(
                        lambda d: d is not None and 0 <= (today - d).days <= 45
                    )
                    to_insert.loc[new_live_mask, "available_date"] = today
                    to_insert.loc[new_live_mask, "grading"] = 1

                out_cols = [
                    "entity_type", "entity_id", "indicator", "obs_date", "available_date",
                    "value", "frequency", "source", "source_series_id", "grading",
                ]
                to_insert = to_insert[out_cols]
            else:
                out_cols = [
                    "entity_type", "entity_id", "indicator", "obs_date", "available_date",
                    "value", "frequency", "source", "source_series_id", "grading",
                ]
                to_insert = incoming[out_cols]

            con.execute("BEGIN TRANSACTION")
            try:
                con.register("tmp_series", to_insert)
                con.execute(
                    """
                    DELETE FROM series_pit
                    WHERE (entity_type, entity_id, indicator, obs_date, available_date) IN (
                        SELECT entity_type, entity_id, indicator, obs_date, available_date
                        FROM tmp_series
                    )
                    """
                )
                con.execute(
                    """
                    INSERT INTO series_pit (
                        entity_type, entity_id, indicator, obs_date, available_date,
                        value, frequency, source, source_series_id, grading
                    )
                    SELECT
                        entity_type, entity_id, indicator, obs_date, available_date,
                        value, frequency, source, source_series_id, grading
                    FROM tmp_series
                    """
                )
                con.unregister("tmp_series")
                con.execute("COMMIT")
            except Exception:
                con.execute("ROLLBACK")
                raise
        return len(to_insert)

    def load_macro_pit(self, countries: list[str], as_of: date) -> pd.DataFrame:
        if not countries or not self.db_path.exists():
            return pd.DataFrame()
        placeholders = ", ".join(["?"] * len(countries))
        query = f"""
            SELECT
                entity_id AS country_code,
                indicator,
                obs_date,
                available_date,
                value,
                COALESCE(grading, 2) AS grading
            FROM series_pit
            WHERE entity_type = 'COUNTRY'
              AND entity_id IN ({placeholders})
              AND available_date <= ?
            ORDER BY entity_id, indicator, obs_date, available_date
        """
        with self._conn(read_only=True) as con:
            df = con.execute(query, [*countries, as_of]).df()
        return _normalize_date_cols(df, ["obs_date", "available_date"])

    def get_price_coverage_summary(self) -> pd.DataFrame:
        if not self.db_path.exists():
            return pd.DataFrame()
        query = """
            WITH ranked AS (
                SELECT
                    ticker, close, date,
                    ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY date DESC) AS rn
                FROM prices_eod
            ),
            latest AS (
                SELECT ticker, close AS last_close FROM ranked WHERE rn = 1
            ),
            stats AS (
                SELECT
                    ticker, COUNT(date) AS bars, MIN(date) AS min_dt,
                    MAX(date) AS max_dt, SUM(div_cash) AS total_div_cash
                FROM prices_eod
                GROUP BY ticker
            )
            SELECT
                i.ticker, i.asset_type, i.country_code, i.region,
                COALESCE(s.bars, 0) AS bars, s.min_dt, s.max_dt,
                ROUND(l.last_close, 2) AS last_close,
                ROUND(COALESCE(s.total_div_cash, 0), 2) AS total_div_cash
            FROM instruments i
            LEFT JOIN stats s ON i.ticker = s.ticker
            LEFT JOIN latest l ON i.ticker = l.ticker
            ORDER BY i.asset_type DESC, i.region, i.ticker
        """
        with self._conn(read_only=True) as con:
            return con.execute(query).df()

    def get_series_coverage_summary(self) -> pd.DataFrame:
        if not self.db_path.exists():
            return pd.DataFrame()
        query = """
            SELECT
                entity_id AS country,
                indicator,
                COUNT(*) AS obs_count,
                COUNT(DISTINCT obs_date) AS unique_periods,
                MIN(obs_date) AS min_obs,
                MAX(obs_date) AS max_obs,
                MIN(COALESCE(grading, 2)) AS best_grade
            FROM series_pit
            WHERE entity_type = 'COUNTRY'
            GROUP BY entity_id, indicator
            ORDER BY entity_id, indicator
        """
        with self._conn(read_only=True) as con:
            return con.execute(query).df()

    def get_universes_and_benchmarks(self) -> dict:
        if not self.db_path.exists():
            return {"universes": [], "benchmarks": [], "min_date": "2015-01-02", "max_date": date.today().isoformat()}
        with self._conn(read_only=True) as con:
            u_rows = con.execute(
                """
                SELECT universe_id, COUNT(DISTINCT ticker) AS cnt
                FROM universe_membership
                GROUP BY universe_id
                ORDER BY universe_id
                """
            ).fetchall()
            b_rows = con.execute(
                """
                SELECT ticker, name
                FROM instruments
                WHERE is_benchmark = TRUE
                ORDER BY ticker
                """
            ).fetchall()
            dt_row = con.execute("SELECT MIN(date), MAX(date) FROM prices_eod").fetchone()

        label_map = {
            "COUNTRY_ETFS_ALL": "Country ETFs — All (OECD 20)",
            "COUNTRY_ETFS_DEV": "Country ETFs — Developed (15)",
            "COUNTRY_ETFS_EM": "Country ETFs — Emerging (5)",
        }
        return {
            "universes": [
                {"id": r[0], "label": label_map.get(r[0], r[0]), "count": int(r[1])}
                for r in u_rows
            ],
            "benchmarks": [
                {"ticker": r[0], "label": f"{r[1]} ({r[0]}:USA)"}
                for r in b_rows
            ],
            "min_date": dt_row[0].isoformat() if dt_row and dt_row[0] else "2015-01-02",
            "max_date": dt_row[1].isoformat() if dt_row and dt_row[1] else date.today().isoformat(),
        }

    def list_screens(self) -> list[dict]:
        if not self.db_path.exists():
            return []
        with self._conn(read_only=True) as con:
            rows = con.execute(
                "SELECT screen_id, name, description, config_json, updated_at FROM saved_screens ORDER BY name"
            ).fetchall()
        return [
            {
                "screen_id": r[0],
                "name": r[1],
                "description": r[2],
                "config": json.loads(r[3]),
                "updated_at": str(r[4]),
            }
            for r in rows
        ]

    def get_screen(self, screen_id: str) -> dict | None:
        if not self.db_path.exists():
            return None
        with self._conn(read_only=True) as con:
            row = con.execute(
                "SELECT screen_id, name, description, config_json, updated_at FROM saved_screens WHERE screen_id = ?",
                [screen_id],
            ).fetchone()
        if not row:
            return None
        return {
            "screen_id": row[0],
            "name": row[1],
            "description": row[2],
            "config": json.loads(row[3]),
            "updated_at": str(row[4]),
        }

    def list_ranking_systems(self) -> list[dict]:
        if not self.db_path.exists():
            return []
        with self._conn(read_only=True) as con:
            rows = con.execute(
                """
                SELECT rank_id, name, target_asset_type, spec_json, created_at, updated_at
                FROM ranking_systems
                ORDER BY LOWER(name)
                """
            ).fetchall()
            screen_rows = con.execute("SELECT config_json FROM saved_screens").fetchall()

        usage_counts: dict[str, int] = {}
        for (cfg_str,) in screen_rows:
            try:
                cfg = json.loads(cfg_str)
                rk = cfg.get("ranking", {})
                if rk.get("mode") == "ranking_system" and rk.get("ranking_system_id"):
                    rs_id = str(rk["ranking_system_id"])
                    usage_counts[rs_id] = usage_counts.get(rs_id, 0) + 1
            except Exception:
                continue

        return [
            {
                "rank_id": r[0],
                "name": r[1],
                "target_asset_type": r[2],
                "spec": json.loads(r[3]),
                "created_at": str(r[4]),
                "updated_at": str(r[5]),
                "screens_count": usage_counts.get(r[0], 0),
            }
            for r in rows
        ]

    def get_ranking_system(self, rank_id: str) -> dict | None:
        if not self.db_path.exists():
            return None
        with self._conn(read_only=True) as con:
            row = con.execute(
                """
                SELECT rank_id, name, target_asset_type, spec_json, created_at, updated_at
                FROM ranking_systems
                WHERE rank_id = ?
                """,
                [rank_id],
            ).fetchone()
        if not row:
            return None
        return {
            "rank_id": row[0],
            "name": row[1],
            "target_asset_type": row[2],
            "spec": json.loads(row[3]),
            "created_at": str(row[4]),
            "updated_at": str(row[5]),
        }

    def save_ranking_system(
        self,
        rank_id: str,
        name: str,
        target_asset_type: str,
        spec: dict,
    ) -> dict:
        spec_str = json.dumps(spec, indent=2)
        with self._conn(read_only=False) as con:
            exists = con.execute(
                "SELECT 1 FROM ranking_systems WHERE rank_id = ?",
                [rank_id],
            ).fetchone()
            if exists:
                con.execute(
                    """
                    UPDATE ranking_systems
                    SET name = ?, target_asset_type = ?, spec_json = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE rank_id = ?
                    """,
                    [name, target_asset_type, spec_str, rank_id],
                )
            else:
                con.execute(
                    """
                    INSERT INTO ranking_systems (rank_id, name, target_asset_type, spec_json)
                    VALUES (?, ?, ?, ?)
                    """,
                    [rank_id, name, target_asset_type, spec_str],
                )
            row = con.execute(
                """
                SELECT rank_id, name, target_asset_type, spec_json, created_at, updated_at
                FROM ranking_systems
                WHERE rank_id = ?
                """,
                [rank_id],
            ).fetchone()
        if row is None:
            raise RuntimeError(f"Failed to retrieve saved ranking system {rank_id}")
        return {
            "rank_id": row[0],
            "name": row[1],
            "target_asset_type": row[2],
            "spec": json.loads(row[3]),
            "created_at": str(row[4]),
            "updated_at": str(row[5]),
        }

    def delete_ranking_system(self, rank_id: str) -> bool:
        if not self.db_path.exists():
            return False
        with self._conn(read_only=False) as con:
            cnt = con.execute(
                "SELECT COUNT(*) FROM ranking_systems WHERE rank_id = ?",
                [rank_id],
            ).fetchone()[0]
            if cnt == 0:
                return False
            con.execute("DELETE FROM ranking_systems WHERE rank_id = ?", [rank_id])
        return True

    def save_screen(self, screen_id: str, name: str, description: str, config: dict) -> dict:
        cfg_str = json.dumps(config, indent=2)
        with self._conn(read_only=False) as con:
            con.execute(
                """
                INSERT OR REPLACE INTO saved_screens (screen_id, name, description, config_json, updated_at)
                VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)
                """,
                [screen_id, name, description, cfg_str],
            )
            row = con.execute(
                "SELECT screen_id, name, description, config_json, updated_at FROM saved_screens WHERE screen_id = ?",
                [screen_id],
            ).fetchone()
        if row is None:
            raise RuntimeError(f"Failed to retrieve saved screen {screen_id}")
        return {
            "screen_id": row[0],
            "name": row[1],
            "description": row[2],
            "config": json.loads(row[3]),
            "updated_at": str(row[4]),
        }

    def list_ranking_systems(self) -> list[dict]:
        if not self.db_path.exists():
            return []
        with self._conn(read_only=True) as con:
            rows = con.execute(
                """
                SELECT rank_id, name, target_asset_type, spec_json, created_at, updated_at
                FROM ranking_systems
                ORDER BY LOWER(name)
                """
            ).fetchall()
            screen_rows = con.execute("SELECT config_json FROM saved_screens").fetchall()

        usage_counts: dict[str, int] = {}
        for (cfg_str,) in screen_rows:
            try:
                cfg = json.loads(cfg_str)
                rk = cfg.get("ranking", {})
                if rk.get("mode") == "ranking_system" and rk.get("ranking_system_id"):
                    rs_id = str(rk["ranking_system_id"])
                    usage_counts[rs_id] = usage_counts.get(rs_id, 0) + 1
            except Exception:
                continue

        return [
            {
                "rank_id": r[0],
                "name": r[1],
                "target_asset_type": r[2],
                "spec": json.loads(r[3]),
                "created_at": str(r[4]),
                "updated_at": str(r[5]),
                "screens_count": usage_counts.get(r[0], 0),
            }
            for r in rows
        ]

    def get_ranking_system(self, rank_id: str) -> dict | None:
        if not self.db_path.exists():
            return None
        with self._conn(read_only=True) as con:
            row = con.execute(
                """
                SELECT rank_id, name, target_asset_type, spec_json, created_at, updated_at
                FROM ranking_systems
                WHERE rank_id = ?
                """,
                [rank_id],
            ).fetchone()
        if not row:
            return None
        return {
            "rank_id": row[0],
            "name": row[1],
            "target_asset_type": row[2],
            "spec": json.loads(row[3]),
            "created_at": str(row[4]),
            "updated_at": str(row[5]),
        }

    def save_ranking_system(
        self,
        rank_id: str,
        name: str,
        target_asset_type: str,
        spec: dict,
    ) -> dict:
        spec_str = json.dumps(spec, indent=2)
        with self._conn(read_only=False) as con:
            exists = con.execute(
                "SELECT 1 FROM ranking_systems WHERE rank_id = ?",
                [rank_id],
            ).fetchone()
            if exists:
                con.execute(
                    """
                    UPDATE ranking_systems
                    SET name = ?, target_asset_type = ?, spec_json = ?, updated_at = CURRENT_TIMESTAMP
                    WHERE rank_id = ?
                    """,
                    [name, target_asset_type, spec_str, rank_id],
                )
            else:
                con.execute(
                    """
                    INSERT INTO ranking_systems (rank_id, name, target_asset_type, spec_json)
                    VALUES (?, ?, ?, ?)
                    """,
                    [rank_id, name, target_asset_type, spec_str],
                )
            row = con.execute(
                """
                SELECT rank_id, name, target_asset_type, spec_json, created_at, updated_at
                FROM ranking_systems
                WHERE rank_id = ?
                """,
                [rank_id],
            ).fetchone()
        if row is None:
            raise RuntimeError(f"Failed to retrieve saved ranking system {rank_id}")
        return {
            "rank_id": row[0],
            "name": row[1],
            "target_asset_type": row[2],
            "spec": json.loads(row[3]),
            "created_at": str(row[4]),
            "updated_at": str(row[5]),
        }

    def delete_ranking_system(self, rank_id: str) -> bool:
        if not self.db_path.exists():
            return False
        with self._conn(read_only=False) as con:
            cnt = con.execute(
                "SELECT COUNT(*) FROM ranking_systems WHERE rank_id = ?",
                [rank_id],
            ).fetchone()[0]
            if cnt == 0:
                return False
            con.execute("DELETE FROM ranking_systems WHERE rank_id = ?", [rank_id])
        return True