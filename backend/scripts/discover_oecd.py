from __future__ import annotations

import io
import time
from typing import Any
import pandas as pd
import requests

OECD_BASE_URL = "https://sdmx.oecd.org/public/rest/data"

# Standard headers from OECD API documentation
HEADERS = {
    "Accept": "application/vnd.sdmx.data+csv; charset=utf-8; version=2",
    "Accept-Encoding": "gzip, deflate",
    "User-Agent": "P123MacroScreener/1.0",
}

# 4 probe countries representing diverse regions
SAMPLE_COUNTRIES = ["USA", "DEU", "POL", "JPN"]
COUNTRIES_JOIN = "+".join(SAMPLE_COUNTRIES)

# Probe dataflows calibrated to modern OECD .Stat Suite
TEST_QUERIES: list[dict[str, Any]] = [
    {
        "indicator": "OECD_CLI",
        "description": "Composite Leading Indicator (Amplitude adjusted, Monthly)",
        "agency": "OECD.SDD.STES",
        "dataflow": "DSD_STES@DF_CLI",
        "version": "",  # Empty for latest version
        "filter_expr": f"{COUNTRIES_JOIN}.M.LI...AA...H",
        "params": {
            "startPeriod": "2023-01",
            "dimensionAtObservation": "AllDimensions",
        },
    },
    {
        "indicator": "CPI_YoY",
        "description": "Consumer Price Index (All items, YoY growth GY, Monthly)",
        "agency": "OECD.SDD.TPS",
        "dataflow": "DSD_PRICES@DF_PRICES_ALL",
        "version": "",
        "filter_expr": f"{COUNTRIES_JOIN}.M.N.CPI.._T.N.GY",
        "params": {
            "startPeriod": "2023-01",
            "dimensionAtObservation": "AllDimensions",
        },
    },
    {
        "indicator": "Yield_Rates",
        "description": "Financial Market Rates (Short-Term 3M and Long-Term 10Y)",
        "agency": "OECD.SDD.STES",
        "dataflow": "DSD_STES@DF_FINMARK",
        "version": "",
        "filter_expr": f"{COUNTRIES_JOIN}.M.IRLT+IRSTCI.PA._Z._Z._Z._Z.N",
        "params": {
            "startPeriod": "2023-01",
            "dimensionAtObservation": "AllDimensions",
        },
    },
    {
        "indicator": "UnempRate",
        "description": "Harmonized Unemployment Rate (Monthly, Age 15+)",
        "agency": "OECD.SDD.TPS",
        "dataflow": "DSD_LFS@DF_IALFS_UNE_M",
        "version": "",
        "filter_expr": f"{COUNTRIES_JOIN}.UNE_LF_M.PT_LF_SUB._Z.Y._T.Y_GE15._Z.M",
        "params": {
            "startPeriod": "2023-01",
            "dimensionAtObservation": "AllDimensions",
        },
    },
    {
        "indicator": "KEI_Backup",
        "description": "Key Economic Indicators (Alternative cross-indicator hub)",
        "agency": "OECD.SDD.STES",
        "dataflow": "DSD_KEI@DF_KEI",
        "version": "",
        "filter_expr": f"{COUNTRIES_JOIN}.M.PRVM.IX.BTE..",
        "params": {
            "startPeriod": "2023-01",
            "dimensionAtObservation": "AllDimensions",
        },
    },
]


def test_dataflow(query: dict[str, Any]) -> None:
    agency = query["agency"]
    dataflow = query["dataflow"]
    version = query.get("version", "")
    dataflow_spec = f"{agency},{dataflow},{version}" if version else f"{agency},{dataflow}"
    url = f"{OECD_BASE_URL}/{dataflow_spec}/{query['filter_expr']}"

    print(f"\n=======================================================")
    print(f"Testing: {query['indicator']} -> {query['description']}")
    print(f"URL: {url}")
    print(f"Params: {query['params']}")

    t0 = time.time()
    try:
        resp = requests.get(url, headers=HEADERS, params=query["params"], timeout=35)
        elapsed = time.time() - t0
        print(f"HTTP Status: {resp.status_code} (took {elapsed:.2f}s)")

        if resp.status_code != 200:
            print(f"[-] FAILED with body:\n{resp.text[:400]}")
            return

        # Parse returned SDMX-CSV stream
        df = pd.read_csv(io.StringIO(resp.text), low_memory=False)
        print(f"[+] SUCCESS! Downloaded {len(df)} rows.")
        print(f"Columns ({len(df.columns)}): {list(df.columns)}")

        # Locate country and date columns
        ref_area_col = next((c for c in df.columns if c.upper() in ["REF_AREA", "REFERENCE_AREA"]), None)
        time_col = next((c for c in df.columns if c.upper() in ["TIME_PERIOD", "TIME"]), None)
        val_col = next((c for c in df.columns if c.upper() in ["OBS_VALUE", "VALUE"]), None)

        if ref_area_col and time_col and val_col:
            countries_found = sorted(df[ref_area_col].dropna().unique().tolist())
            latest_time = df[time_col].max()
            earliest_time = df[time_col].min()

            print(f"Countries present: {countries_found}")
            print(f"Date range: {earliest_time} -> {latest_time}")
            print("\nSample Data (First 4 rows):")
            sample_cols = [c for c in [ref_area_col, time_col, val_col, "MEASURE", "UNIT_MEASURE"] if c in df.columns]
            print(df[sample_cols].head(4).to_string(index=False))
        else:
            print("Preview first 2 rows:")
            print(df.head(2).to_string(index=False))

    except Exception as ex:
        print(f"[-] Exception: {ex}")


def main() -> None:
    print("=== Probing OECD Data Explorer SDMX API (2026 Endpoint) ===")
    print(f"Test Countries: {SAMPLE_COUNTRIES}")

    for q in TEST_QUERIES:
        test_dataflow(q)
        time.sleep(1.0)  # Gentle delay between requests


if __name__ == "__main__":
    main()