from __future__ import annotations

import argparse
from backend.db.repository import DuckDBRepository
from backend.ingest.oecd import sync_oecd_macro
from backend.ingest.oecd_revisions import sync_oecd_revisions


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Milestone 2 (True PiT OECD Macro Vintages)")
    parser.add_argument("--start-year", type=int, default=2014, help="Edition start year for full vintage backfill")
    parser.add_argument("--live", action="store_true", help="Fast live sync (latest 3 editions + stamp today on new releases)")
    parser.add_argument("--reset-all", action="store_true", help="Clear series_pit completely before syncing")
    parser.add_argument("--resume", action="store_true", help="Skip Grade-1 revision indicators already stored in DB")
    args = parser.parse_args()

    repo = DuckDBRepository()
    repo.init_schema()

    if args.reset_all:
        deleted = repo.clear_all_series_pit()
        print(f"0. Cleared {deleted} existing rows from series_pit.\n")

    print("1. Extracting unique OECD countries...")
    countries = repo.get_country_codes(asset_type="COUNTRY_ETF")
    print(f"   Targeting {len(countries)} countries: {countries}\n")

    print("2. Syncing True Historical Vintages (OECD DF_STES_REVISIONS)...")
    sync_oecd_revisions(
        repo,
        countries,
        start_year=args.start_year,
        only_recent_editions=3 if args.live else None,
        resume=args.resume,
    )

    print("\n3. Syncing Unrevised Yields & EM CPI Fallback (OECD Catalog)...")
    sync_oecd_macro(
        repo,
        countries,
        start_period=f"{args.start_year}-01",
        live_mode=args.live,
    )

    print("\n4. Macro Coverage Summary (Unique Periods & Stored Vintage Transitions):")
    summary = repo.get_series_coverage_summary()
    if not summary.empty:
        piv_cnt = summary.pivot(index="country", columns="indicator", values="unique_periods").fillna(0).astype(int)
        piv_vint = summary.pivot(index="country", columns="indicator", values="obs_count").fillna(0).astype(int)
        print("\n=== Unique Observation Periods per Country ===")
        print(piv_cnt.to_string())
        print("\n=== Stored Vintage Rows (Including Revisions) ===")
        print(piv_vint.to_string())


if __name__ == "__main__":
    main()