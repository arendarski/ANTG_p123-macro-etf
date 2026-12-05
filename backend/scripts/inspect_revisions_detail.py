from __future__ import annotations

import io
import time
import pandas as pd
import requests

from backend.db.repository import DuckDBRepository

DATA_URL = (
    "https://sdmx.oecd.org/public/rest/data/"
    "OECD.SDD.STES,DSD_STES_REVISIONS@DF_STES_REVISIONS"
)
HEADERS = {
    "Accept": "application/vnd.sdmx.data+csv; charset=utf-8; version=2",
    "Accept-Encoding": "gzip, deflate",
    "Accept-Language": "en",
    "User-Agent": "P123MacroScreener/1.0",
}

TARGET_MEASURES = ["B1GQ_Q", "PRVM", "UNEMP", "CP", "LI_AA", "CA", "B1GQ_V"]


def fetch_rev_csv(countries: list[str], measure: str, editions: list[str], start_period: str) -> pd.DataFrame:
    # Dimension order: REF_AREA . FREQ . MEASURE . UNIT_MEASURE . ACTIVITY . EDITION
    filter_expr = f"{'+'.join(countries)}..{measure}...{'+'.join(editions)}"
    url = f"{DATA_URL}/{filter_expr}"
    resp = requests.get(
        url,
        headers=HEADERS,
        params={"startPeriod": start_period, "dimensionAtObservation": "AllDimensions"},
        timeout=45,
    )
    if resp.status_code != 200:
        print(f"   [HTTP {resp.status_code}] {measure}: {resp.text[:200]}")
        return pd.DataFrame()
    return pd.read_csv(io.StringIO(resp.text), low_memory=False)


def check_slices(countries: list[str]) -> None:
    print("=== 1. Checking (FREQ, UNIT_MEASURE, ACTIVITY) Slices in EDITION=202611 ===")
    for m in TARGET_MEASURES:
        df = fetch_rev_csv(countries, m, ["202611"], start_period="2025-01")
        if df.empty:
            print(f"\n[{m}] -> Empty")
            continue

        print(f"\n[{m}] ({len(df)} rows, {df['REF_AREA'].nunique()} countries)")
        grouped = (
            df.groupby(["FREQ", "UNIT_MEASURE", "ACTIVITY"], dropna=False)
            .agg(
                countries=("REF_AREA", "nunique"),
                rows=("OBS_VALUE", "count"),
                max_period=("TIME_PERIOD", "max"),
            )
            .reset_index()
        )
        print(grouped.to_string(index=False))

        # Check which countries ONLY have Quarterly (if M and Q both exist)
        if set(df["FREQ"].unique()) == {"M", "Q"}:
            m_ctry = set(df[df["FREQ"] == "M"]["REF_AREA"].unique())
            q_only = sorted(set(df["REF_AREA"].unique()) - m_ctry)
            print(f"   -> Q-only countries: {q_only}")
        time.sleep(0.3)


def check_editions_and_cutoff() -> None:
    print("\n=== 2. Checking Historical Edition Depth (2014 -> 2026) & 202610 vs 202611 Cutoff ===")
    sample = ["USA", "DEU", "POL", "SWE"]
    editions = ["201406", "201606", "201806", "202006", "202206", "202406", "202609", "202610", "202611"]

    for m in ["B1GQ_Q", "PRVM", "UNEMP"]:
        df = fetch_rev_csv(sample, m, editions, start_period="2014-01")
        if df.empty:
            continue
        ed_summary = (
            df.groupby("EDITION")
            .agg(
                countries=("REF_AREA", "nunique"),
                min_per=("TIME_PERIOD", "min"),
                max_per=("TIME_PERIOD", "max"),
                rows=("OBS_VALUE", "count"),
            )
            .reset_index()
        )
        print(f"\n[{m}] Historical Edition Depth (sample={sample}):")
        print(ed_summary.to_string(index=False))

        # Compare latest periods in 202610 vs 202611
        recent = df[df["EDITION"].astype(str).isin(["202610", "202611"])].copy()
        if m == "B1GQ_Q":
            recent = recent[recent["TIME_PERIOD"].isin(["2026-Q1", "2026-Q2", "2026-Q3"])]
        else:
            recent = recent[recent["TIME_PERIOD"].isin(["2026-07", "2026-08", "2026-09", "2026-10", "2026-Q2", "2026-Q3"])]
        if not recent.empty:
            piv = recent.pivot_table(
                index=["REF_AREA", "FREQ", "TIME_PERIOD"],
                columns="EDITION",
                values="OBS_VALUE",
                aggfunc="first",
            )
            print(f"\n[{m}] 202610 vs 202611 Snapshot Comparison:")
            print(piv.to_string())
        time.sleep(0.3)


def main() -> None:
    repo = DuckDBRepository()
    countries = repo.get_country_codes(asset_type="COUNTRY_ETF")
    check_slices(countries)
    check_editions_and_cutoff()


if __name__ == "__main__":
    main()