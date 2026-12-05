from __future__ import annotations

import io
import pandas as pd
import requests

OECD_BASE_URL = "https://sdmx.oecd.org/public/rest/data"
HEADERS = {
    "Accept": "application/vnd.sdmx.data+csv; charset=utf-8; version=2",
    "Accept-Encoding": "gzip, deflate",
    "User-Agent": "P123MacroScreener/1.0",
}

COUNTRIES = "USA+DEU+POL+JPN"

# Test Candidates
tests = [
    {
        "name": "CPI_YoY (SDMX v1 empty dot syntax)",
        "url": f"{OECD_BASE_URL}/OECD.SDD.TPS,DSD_PRICES@DF_PRICES_ALL/{COUNTRIES}.M.N.CPI.._T.N.GY",
        "params": {"startPeriod": "2023-01", "dimensionAtObservation": "AllDimensions"},
    },
    {
        "name": "GDP_YoY Candidate A (DF_QNA simplified key)",
        "url": f"{OECD_BASE_URL}/OECD.SDD.NAD,DSD_NAMAIN1@DF_QNA/Q.Y.{COUNTRIES}.S1.S1.B1GQ......",
        "params": {"startPeriod": "2023-Q1", "dimensionAtObservation": "AllDimensions"},
    },
    {
        "name": "GDP_YoY Candidate B (DF_KEI Quarterly Real GDP Growth GY)",
        "url": f"{OECD_BASE_URL}/OECD.SDD.STES,DSD_KEI@DF_KEI/{COUNTRIES}.Q.B1_GE.GY...",
        "params": {"startPeriod": "2023-Q1", "dimensionAtObservation": "AllDimensions"},
    },
]

for t in tests:
    print(f"\nTesting: {t['name']}")
    print(f"URL: {t['url']}")
    try:
        r = requests.get(t["url"], headers=HEADERS, params=t["params"], timeout=30)
        print(f"Status: {r.status_code}")
        if r.status_code == 200:
            df = pd.read_csv(io.StringIO(r.text), low_memory=False)
            ref_col = next((c for c in df.columns if c.upper() in ["REF_AREA", "REFERENCE_AREA"]), None)
            val_col = next((c for c in df.columns if c.upper() in ["OBS_VALUE", "VALUE"]), None)
            time_col = next((c for c in df.columns if c.upper() in ["TIME_PERIOD", "TIME"]), None)
            print(f"[+] SUCCESS: {len(df)} rows across {df[ref_col].unique() if ref_col else []}")
            if ref_col and time_col and val_col:
                print(df[[ref_col, time_col, val_col]].head(3).to_string(index=False))
        else:
            print(f"[-] Body: {r.text[:250]}")
    except Exception as e:
        print(f"[-] Error: {e}")