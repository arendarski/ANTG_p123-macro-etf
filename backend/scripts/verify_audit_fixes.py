from __future__ import annotations

import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import duckdb
import pandas as pd
from fastapi.testclient import TestClient

from backend.db.repository import DuckDBRepository
from backend.engine.context import EvaluationContext
from backend.engine.factors_macro import compute_macro_spreads
from backend.engine.parser import evaluate_bool_rule, evaluate_rule


class AuditFixesTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_p123.duckdb"
        self.repo = DuckDBRepository(self.db_path)
        self.repo.init_schema()

        self.repo.upsert_instruments([
            {"ticker": "EWG", "name": "Germany", "asset_type": "COUNTRY_ETF", "family": "iShares", "country_code": "DEU", "region": "Developed Europe", "currency_code": "EUR"},
            {"ticker": "EWJ", "name": "Japan", "asset_type": "COUNTRY_ETF", "family": "iShares", "country_code": "JPN", "region": "Developed APAC", "currency_code": "JPY"},
            {"ticker": "EPOL", "name": "Poland", "asset_type": "COUNTRY_ETF", "family": "iShares", "country_code": "POL", "region": "Emerging Markets", "currency_code": "PLN"},
            {"ticker": "SPY", "name": "USA", "asset_type": "COUNTRY_ETF", "family": "SPDR", "country_code": "USA", "region": "North America", "currency_code": "USD", "is_benchmark": True},
        ])
        self.repo.upsert_universe_membership([
            {"universe_id": "COUNTRY_ETFS_ALL", "ticker": t, "effective_from": "2015-01-01", "effective_to": None}
            for t in ("EWG", "EWJ", "EPOL", "SPY")
        ])

        # Seed 250 daily prices for SMA(200)
        dates = [date(2026, 1, 1) + timedelta(days=i) for i in range(250)]
        for t, base in [("EWG", 40.0), ("EWJ", 80.0), ("EPOL", 30.0), ("SPY", 500.0)]:
            df_p = pd.DataFrame({
                "ticker": t,
                "date": dates,
                "open": base,
                "high": base + 1.0,
                "low": base - 1.0,
                "close": [base + (0.05 * i if t in ("EWG", "EPOL") else -0.05 * i) for i in range(250)],
                "volume": 1_000_000,
                "adj_open": base,
                "adj_high": base + 1.0,
                "adj_low": base - 1.0,
                "adj_close": [base + (0.05 * i if t in ("EWG", "EPOL") else -0.05 * i) for i in range(250)],
                "adj_volume": 1_000_000,
                "div_cash": 0.0,
                "split_factor": 1.0,
            })
            self.repo.upsert_prices(t, df_p)

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_c1_revision_vintages_dedup_and_purge_grade2(self) -> None:
        # Insert legacy Grade-2 row first
        df_g2 = pd.DataFrame([{
            "entity_type": "COUNTRY", "entity_id": "POL", "indicator": "GDP_YoY",
            "obs_date": date(2026, 6, 30), "available_date": date(2026, 8, 15),
            "value": 3.50, "frequency": "Q", "source": "OECD", "source_series_id": "OLD", "grading": 2,
        }])
        self.repo.upsert_series_pit(df_g2)

        # Insert Grade-1 vintage -> should purge Grade-2 and keep 1 row
        df_g1 = pd.DataFrame([{
            "entity_type": "COUNTRY", "entity_id": "POL", "indicator": "GDP_YoY",
            "obs_date": date(2026, 6, 30), "available_date": date(2026, 8, 31),
            "value": 3.98, "frequency": "Q", "source": "OECD_REV", "source_series_id": "REV", "grading": 1,
        }])
        inserted_1 = self.repo.insert_revision_vintages(df_g1)
        self.assertEqual(inserted_1, 1)

        # Re-insert SAME value under a newer live edition -> must NOT create fake duplicate!
        df_live_same = pd.DataFrame([{
            "entity_type": "COUNTRY", "entity_id": "POL", "indicator": "GDP_YoY",
            "obs_date": date(2026, 6, 30), "available_date": date(2026, 11, 30),
            "value": 3.98, "frequency": "Q", "source": "OECD_REV", "source_series_id": "REV", "grading": 1,
        }])
        inserted_2 = self.repo.insert_revision_vintages(df_live_same)
        self.assertEqual(inserted_2, 0)

        # Insert genuine revision -> MUST keep both vintages (total 2)
        df_live_rev = pd.DataFrame([{
            "entity_type": "COUNTRY", "entity_id": "POL", "indicator": "GDP_YoY",
            "obs_date": date(2026, 6, 30), "available_date": date(2026, 12, 4),
            "value": 4.12, "frequency": "Q", "source": "OECD_REV", "source_series_id": "REV", "grading": 1,
        }])
        inserted_3 = self.repo.insert_revision_vintages(df_live_rev)
        self.assertEqual(inserted_3, 1)

        loaded = self.repo.load_macro_pit(["POL"], date(2026, 12, 4))
        self.assertEqual(len(loaded), 2)

    def test_c3_boolean_arithmetic_and_w1_frank_scope_and_w2_bounds(self) -> None:
        df_m = pd.DataFrame([
            {"entity_type": "COUNTRY", "entity_id": "DEU", "indicator": "GDP_YoY", "obs_date": date(2026, 6, 30), "available_date": date(2026, 8, 31), "value": 2.5, "frequency": "Q", "source": "OECD_REV", "source_series_id": "R", "grading": 1},
            {"entity_type": "COUNTRY", "entity_id": "POL", "indicator": "GDP_YoY", "obs_date": date(2026, 6, 30), "available_date": date(2026, 8, 31), "value": 3.9, "frequency": "Q", "source": "OECD_REV", "source_series_id": "R", "grading": 1},
            {"entity_type": "COUNTRY", "entity_id": "JPN", "indicator": "GDP_YoY", "obs_date": date(2026, 6, 30), "available_date": date(2026, 8, 31), "value": 1.0, "frequency": "Q", "source": "OECD_REV", "source_series_id": "R", "grading": 1},
            # USA missing GDP_YoY -> NA
        ])
        self.repo.insert_revision_vintages(df_m)

        ctx = EvaluationContext(repo=self.repo, rank_dt=date(2026, 9, 7), universe_id="COUNTRY_ETFS_ALL", benchmark_ticker="SPY")
        ctx.initialize()
        compute_macro_spreads(ctx)

        # C-3: EWG & EPOL pass both Close(0)>SMA(200) and GDP_YoY>2 -> score MUST be 2.0 (not True/1.0!)
        score = evaluate_rule(ctx, "(Close(0) > SMA(200)) + (GDP_YoY > 2)")
        row_map = dict(zip(ctx.data["ticker"], score))
        self.assertEqual(row_map["EWG"], 2.0)
        self.assertEqual(row_map["EPOL"], 2.0)
        self.assertEqual(row_map["EWJ"], 0.0)
        self.assertTrue(pd.isna(row_map["SPY"]))

        # Kleene NOT on NA comparison -> must remain False at rule boundary
        not_res = evaluate_bool_rule(ctx, "NOT (GDP_YoY > 2)")
        not_map = dict(zip(ctx.data["ticker"], not_res))
        self.assertFalse(not_map["SPY"])
        self.assertTrue(not_map["EWJ"])

        # W-1: FRank #Region ranks each 1-ETF region at 100.0
        reg_rank = evaluate_rule(ctx, 'FRank("GDP_YoY", #Region, #DESC)')
        reg_map = dict(zip(ctx.data["ticker"], reg_rank))
        self.assertEqual(reg_map["EWG"], 100.0)
        self.assertEqual(reg_map["EPOL"], 100.0)
        with self.assertRaises(ValueError):
            evaluate_rule(ctx, 'FRank("GDP_YoY", #InvalidScope)')

        # W-2: Bounds validation
        for bad_expr in ("RSI(0)", "Close(-1)", "SMA(50, -1)", "10 / 0 = 0"):
            if "/ 0" in bad_expr:
                # Division by zero must return False (NA), not crash
                self.assertFalse(evaluate_bool_rule(ctx, bad_expr).any())
            else:
                with self.assertRaises(ValueError):
                    evaluate_rule(ctx, bad_expr)

        # W-5: Discontinued series (>270d stale) returns NA across Macro(..., offset)
        df_stale = pd.DataFrame([
            {"entity_type": "COUNTRY", "entity_id": "POL", "indicator": "OECD_CLI", "obs_date": date(2023, 1, 31), "available_date": date(2023, 2, 28), "value": 99.0, "frequency": "M", "source": "OECD_REV", "source_series_id": "R", "grading": 1},
            {"entity_type": "COUNTRY", "entity_id": "POL", "indicator": "OECD_CLI", "obs_date": date(2023, 2, 28), "available_date": date(2023, 3, 31), "value": 99.5, "frequency": "M", "source": "OECD_REV", "source_series_id": "R", "grading": 1},
        ])
        self.repo.insert_revision_vintages(df_stale)
        ctx2 = EvaluationContext(repo=self.repo, rank_dt=date(2026, 9, 7), universe_id="COUNTRY_ETFS_ALL", benchmark_ticker="SPY")
        ctx2.initialize()
        stale_off1 = evaluate_rule(ctx2, 'Macro("OECD_CLI", 1)')
        self.assertTrue(stale_off1.isna().all())

    def test_c2_api_lifespan_and_w6_dto_validation(self) -> None:
        # Simulate pre-upgrade DuckDB without grading column
        legacy_path = Path(self.tmp_dir.name) / "legacy.duckdb"
        con = duckdb.connect(str(legacy_path))
        con.execute("CREATE TABLE series_pit (entity_type VARCHAR, entity_id VARCHAR, indicator VARCHAR, obs_date DATE, available_date DATE, value DOUBLE, frequency VARCHAR, source VARCHAR, source_series_id VARCHAR)")
        con.close()

        legacy_repo = DuckDBRepository(legacy_path)
        import backend.api.main as api_main
        with patch.object(api_main, "repo", legacy_repo):
            with TestClient(api_main.app) as client:
                # C-2: lifespan ran init_schema -> grading column now exists
                r_meta = client.get("/api/metadata")
                self.assertEqual(r_meta.status_code, 200)

                # W-6: Invalid rebalance_freq & negative slippage rejected with 422
                r_bad = client.post("/api/backtest/run", json={
                    "config": {"universe_id": "COUNTRY_ETFS_ALL", "benchmark": "SPY", "rules": [], "ranking": {"mode": "quick", "formula": "GDP_YoY"}},
                    "start_date": "2026-01-01",
                    "end_date": "2026-09-01",
                    "rebalance_freq": "BAD_FREQ",
                    "slippage_pct": -1.0,
                })
                self.assertEqual(r_bad.status_code, 422)


if __name__ == "__main__":
    unittest.main(verbosity=2)