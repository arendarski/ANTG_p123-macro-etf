from __future__ import annotations

import tempfile
import unittest
from datetime import date, timedelta
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from backend.db.repository import DuckDBRepository
from backend.engine.backtester import BacktestConfig, run_backtest
from backend.engine.screener import RankingSpec, RuleItem, ScreenConfig, run_screen


class RankingSystemsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp_dir = tempfile.TemporaryDirectory()
        self.db_path = Path(self.tmp_dir.name) / "test_rs.duckdb"
        self.repo = DuckDBRepository(self.db_path)
        self.repo.init_schema()

        self.repo.upsert_instruments([
            {"ticker": "EWG", "name": "Germany", "asset_type": "COUNTRY_ETF", "family": "iShares", "country_code": "DEU", "region": "Developed Europe", "currency_code": "EUR"},
            {"ticker": "EWQ", "name": "France", "asset_type": "COUNTRY_ETF", "family": "iShares", "country_code": "FRA", "region": "Developed Europe", "currency_code": "EUR"},
            {"ticker": "EWJ", "name": "Japan", "asset_type": "COUNTRY_ETF", "family": "iShares", "country_code": "JPN", "region": "Developed APAC", "currency_code": "JPY"},
            {"ticker": "SPY", "name": "USA", "asset_type": "COUNTRY_ETF", "family": "SPDR", "country_code": "USA", "region": "North America", "currency_code": "USD", "is_benchmark": True},
        ])
        self.repo.upsert_universe_membership([
            {"universe_id": "COUNTRY_ETFS_ALL", "ticker": t, "effective_from": "2015-01-01", "effective_to": None}
            for t in ("EWG", "EWQ", "EWJ", "SPY")
        ])

        dates = [date(2026, 1, 1) + timedelta(days=i) for i in range(250)]
        for t, base, slope in [("EWG", 40.0, 0.05), ("EWQ", 35.0, 0.02), ("EWJ", 80.0, -0.05), ("SPY", 500.0, 0.04)]:
            df_p = pd.DataFrame({
                "ticker": t,
                "date": dates,
                "open": base,
                "high": base + 1.0,
                "low": base - 1.0,
                "close": [base + slope * i for i in range(250)],
                "volume": 1_000_000,
                "adj_open": base,
                "adj_high": base + 1.0,
                "adj_low": base - 1.0,
                "adj_close": [base + slope * i for i in range(250)],
                "adj_volume": 1_000_000,
                "div_cash": 0.0,
                "split_factor": 1.0,
            })
            self.repo.upsert_prices(t, df_p)

        macro_rows = [
            {"entity_type": "COUNTRY", "entity_id": "DEU", "indicator": "Yield10Y", "obs_date": date(2026, 7, 31), "available_date": date(2026, 8, 2), "value": 2.8, "frequency": "M", "source": "OECD", "source_series_id": "Y", "grading": 1},
            {"entity_type": "COUNTRY", "entity_id": "FRA", "indicator": "Yield10Y", "obs_date": date(2026, 7, 31), "available_date": date(2026, 8, 2), "value": 3.2, "frequency": "M", "source": "OECD", "source_series_id": "Y", "grading": 1},
            {"entity_type": "COUNTRY", "entity_id": "JPN", "indicator": "Yield10Y", "obs_date": date(2026, 7, 31), "available_date": date(2026, 8, 2), "value": 1.0, "frequency": "M", "source": "OECD", "source_series_id": "Y", "grading": 1},
            {"entity_type": "COUNTRY", "entity_id": "USA", "indicator": "Yield10Y", "obs_date": date(2026, 7, 31), "available_date": date(2026, 8, 2), "value": 4.2, "frequency": "M", "source": "OECD", "source_series_id": "Y", "grading": 1},
            {"entity_type": "COUNTRY", "entity_id": "DEU", "indicator": "CPI_YoY", "obs_date": date(2026, 7, 31), "available_date": date(2026, 8, 25), "value": 2.0, "frequency": "M", "source": "OECD_REV", "source_series_id": "C", "grading": 1},
            {"entity_type": "COUNTRY", "entity_id": "FRA", "indicator": "CPI_YoY", "obs_date": date(2026, 7, 31), "available_date": date(2026, 8, 25), "value": 1.5, "frequency": "M", "source": "OECD_REV", "source_series_id": "C", "grading": 1},
            {"entity_type": "COUNTRY", "entity_id": "JPN", "indicator": "CPI_YoY", "obs_date": date(2026, 7, 31), "available_date": date(2026, 8, 25), "value": 2.5, "frequency": "M", "source": "OECD_REV", "source_series_id": "C", "grading": 1},
            # USA missing CPI_YoY intentionally to test NA handling
        ]
        self.repo.upsert_series_pit(pd.DataFrame(macro_rows))

    def tearDown(self) -> None:
        self.tmp_dir.cleanup()

    def test_starter_seed_and_crud(self) -> None:
        items = self.repo.list_ranking_systems()
        self.assertGreaterEqual(len(items), 1)
        self.assertEqual(items[0]["rank_id"], "global-macro-momentum")

        spec = {
            "category": "Test",
            "ranking_method": "percentile_na_neutral",
            "currency": "USD",
            "root": {
                "id": "root",
                "type": "composite",
                "label": "Custom RS",
                "weight": 100,
                "sort_dir": "DESC",
                "children": [
                    {
                        "id": "f1",
                        "type": "formula",
                        "label": "Nominal 10Y",
                        "weight": 1,
                        "rank_type": "higher",
                        "scope": "universe",
                        "formula": "Yield10Y",
                    }
                ],
            },
        }
        saved = self.repo.save_ranking_system("custom-rs", "Custom RS", "COUNTRY_ETF", spec)
        self.assertEqual(saved["name"], "Custom RS")
        loaded = self.repo.get_ranking_system("custom-rs")
        self.assertIsNotNone(loaded)
        self.assertTrue(self.repo.delete_ranking_system("custom-rs"))
        self.assertIsNone(self.repo.get_ranking_system("custom-rs"))

    def test_nested_composite_zero_weight_boolean_and_region_scope(self) -> None:
        # Zero-weight exclusion: f_zero should be ignored because f_yield has weight 1
        # Boolean node: EWJ has negative slope (False), others True
        # Region scope: EWQ (RealYield=1.7) > EWG (RealYield=0.8) within Developed Europe
        spec = {
            "category": "Unclassified",
            "ranking_method": "percentile_na_neutral",
            "currency": "USD",
            "root": {
                "id": "root",
                "type": "composite",
                "label": "Nested Test",
                "weight": 100,
                "sort_dir": "DESC",
                "children": [
                    {
                        "id": "c_macro",
                        "type": "composite",
                        "label": "Macro",
                        "weight": 50,
                        "sort_dir": "SUM",
                        "children": [
                            {
                                "id": "f_real",
                                "type": "formula",
                                "label": "RealYield Regional",
                                "weight": 2,
                                "rank_type": "higher",
                                "scope": "region",
                                "formula": "RealYield10Y",
                            },
                            {
                                "id": "f_zero",
                                "type": "formula",
                                "label": "Excluded Zero Weight",
                                "weight": 0,
                                "rank_type": "lower",
                                "scope": "universe",
                                "formula": "Yield10Y",
                            },
                        ],
                    },
                    {
                        "id": "c_trend",
                        "type": "composite",
                        "label": "Trend",
                        "weight": 50,
                        "sort_dir": "DESC",
                        "children": [
                            {
                                "id": "f_bool",
                                "type": "formula",
                                "label": "Above SMA200",
                                "weight": 0,
                                "rank_type": "boolean",
                                "scope": "universe",
                                "formula": "Close(0) > SMA(200)",
                            }
                        ],
                    },
                ],
            },
        }
        self.repo.save_ranking_system("nested-test", "Nested Test", "COUNTRY_ETF", spec)

        cfg = ScreenConfig(
            universe_id="COUNTRY_ETFS_ALL",
            benchmark="SPY",
            max_stocks=0,
            rules=[],
            ranking=RankingSpec(mode="ranking_system", ranking_system_id="nested-test"),
        )
        res = run_screen(self.repo, cfg, as_of=date(2026, 9, 7))
        rank_map = dict(zip(res.rows["ticker"], res.rows["Rank"]))
        # EWQ leads EWG inside Developed Europe and passes SMA200; EWJ fails SMA200 and has negative RealYield
        self.assertGreater(rank_map["EWQ"], rank_map["EWG"])
        self.assertGreater(rank_map["EWG"], rank_map["EWJ"])

        # Verify backtest also works cleanly with ranking_system mode
        bt_cfg = BacktestConfig(
            screen=cfg,
            start_date=date(2026, 8, 1),
            end_date=date(2026, 9, 7),
            rebalance_freq="2W",
        )
        bt = run_backtest(self.repo, bt_cfg)
        self.assertGreaterEqual(len(bt.periods), 1)

    def test_api_endpoints(self) -> None:
        import backend.api.main as api_main

        with patch.object(api_main, "repo", self.repo):
            with TestClient(api_main.app) as client:
                r_list = client.get("/api/ranking-systems")
                self.assertEqual(r_list.status_code, 200)
                self.assertGreaterEqual(len(r_list.json()), 1)

                r_val_ok = client.post("/api/ranking-systems/validate-formula", json={"formula": "RealYield10Y > 0"})
                self.assertTrue(r_val_ok.json()["valid"])

                r_val_bad = client.post("/api/ranking-systems/validate-formula", json={"formula": "RealYield10Y > ("})
                self.assertFalse(r_val_bad.json()["valid"])

                payload = {
                    "rank_id": "api-test-rs",
                    "name": "API Test RS",
                    "target_asset_type": "COUNTRY_ETF",
                    "spec": {
                        "category": "Unclassified",
                        "ranking_method": "percentile_na_negative",
                        "currency": "USD",
                        "root": {
                            "id": "root",
                            "type": "composite",
                            "label": "API Test RS",
                            "weight": 100,
                            "sort_dir": "DESC",
                            "children": [
                                {
                                    "id": "n1",
                                    "type": "formula",
                                    "label": "Yield 10Y",
                                    "weight": 1,
                                    "rank_type": "higher",
                                    "scope": "universe",
                                    "formula": "Yield10Y",
                                }
                            ],
                        },
                    },
                }
                r_save = client.post("/api/ranking-systems", json=payload)
                self.assertEqual(r_save.status_code, 200)

                r_screen = client.post("/api/screen/run", json={
                    "config": {
                        "universe_id": "COUNTRY_ETFS_ALL",
                        "benchmark": "SPY",
                        "max_stocks": 0,
                        "rules": [],
                        "ranking": {"mode": "ranking_system", "ranking_system_id": "api-test-rs"},
                    },
                    "as_of": "2026-09-07",
                })
                self.assertEqual(r_screen.status_code, 200)
                rows = r_screen.json()["rows"]
                self.assertEqual(rows[0]["ticker"], "SPY")  # USA has highest Yield10Y (4.2%)

                r_del = client.delete("/api/ranking-systems/api-test-rs")
                self.assertEqual(r_del.status_code, 200)


if __name__ == "__main__":
    unittest.main(verbosity=2)
