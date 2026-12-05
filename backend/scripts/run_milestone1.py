from __future__ import annotations

import argparse
from datetime import date

from backend.config import DEFAULT_PRICE_START_DATE
from backend.db.repository import DataRepository, DuckDBRepository
from backend.ingest.universe_etf import seed_etf_universe
from backend.ingest.tiingo import sync_all_prices


def print_verification_report(repo: DataRepository, as_of_date: date) -> None:
    all_active = repo.get_active_universe_tickers(as_of_date, "COUNTRY_ETFS_ALL")
    dev_active = repo.get_active_universe_tickers(as_of_date, "COUNTRY_ETFS_DEV")
    em_active = repo.get_active_universe_tickers(as_of_date, "COUNTRY_ETFS_EM")

    print(f"\n=== Milestone 1 Verification (As Of {as_of_date}) ===")
    print(f"COUNTRY_ETFS_ALL : {len(all_active)} ETFs")
    print(f"COUNTRY_ETFS_DEV : {len(dev_active)} ETFs")
    print(f"COUNTRY_ETFS_EM  : {len(em_active)} ETFs")

    screens = repo.list_screens()
    print(f"Saved screens    : {[(s['screen_id'], s['name']) for s in screens]}")

    summary = repo.get_price_coverage_summary()
    print("\n" + summary.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 1 (Single DuckDB + Tiingo)")
    parser.add_argument("--start-date", default=DEFAULT_PRICE_START_DATE)
    parser.add_argument("--end-date", default=date.today().isoformat())
    parser.add_argument("--full-refresh", action="store_true", help="Ignore incremental cache")
    args = parser.parse_args()

    repo = DuckDBRepository()

    print("1. Initializing single DuckDB database (data/p123.duckdb)...")
    repo.init_schema()

    print("2. Seeding Country ETFs & Benchmarks...")
    tickers = seed_etf_universe(repo)
    print(f"   Seeded {len(tickers)} ETFs (36 Country ETFs + 4 Benchmarks)")

    print("3. Syncing EOD prices from Tiingo...")
    sync_all_prices(
        repo=repo,
        tickers=tickers,
        start_date=args.start_date,
        end_date=args.end_date,
        incremental=not args.full_refresh,
    )

    print_verification_report(repo, date.fromisoformat(args.end_date))


if __name__ == "__main__":
    main()