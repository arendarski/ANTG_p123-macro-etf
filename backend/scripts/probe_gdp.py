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

# Candidate queries for Quarterly Real GDP
candidates = [
    {
        "name": "Candidate 1: DSD_NAMAIN1@DF_QNA with 13-dimension key",
        "agency": "OECD.SDD.NAD",
        "dataflow": "DSD_NAMAIN1@DF_QNA",
        "key": f"Q.Y.{COUNTRIES}.S1.S1.B1GQ.......",  # Exactly 13 positions
        "params": {"startPeriod": "2023-Q1", "dimensionAtObservation": "AllDimensions"},
    },
    {
        "name": "Candidate 2: DSD_NAMAIN1@DF_QNA Table 0102 with exact attributes",
        "agency": "OECD.SDD.NAD",
        "dataflow": "DSD_NAMAIN1@DF_QNA",
        "key": f"Q.Y.{COUNTRIES}.S1.S1.B1GQ._Z._Z._Z.PC.L.G1.T0102",
        "params": {"startPeriod": "2023-Q1", "dimensionAtObservation": "AllDimensions"},
    },
    {
        "name": "Candidate 3: DSD_STES@DF_KEI Quarterly GDP B1_GE",
        "agency": "OECD.SDD.STES",
        "dataflow": "DSD_KEI@DF_KEI",
        "key": f"{COUNTRIES}.Q.B1_GE.IX.PA..",
        "params": {"startPeriod": "2023-Q1", "dimensionAtObservation": "AllDimensions"},
    },
    {
        "name": "Candidate 4: DSD_STES@DF_KEI Quarterly GDP with measure B1GQ",
        "agency": "OECD.SDD.STES",
        "dataflow": "DSD_KEI@DF_KEI",
        "key": f"{COUNTRIES}.Q.B1GQ.IX.PA..",
        "params": {"startPeriod": "2023-Q1", "dimensionAtObservation": "AllDimensions"},
    },
]

for c in candidates:
    url = f"{OECD_BASE_URL}/{c['agency']},{c['dataflow']}/{c['key']}"
    print(f"\nTesting: {c['name']}")
    print(f"URL: {url}")
    try:
        r = requests.get(url, headers=HEADERS, params=c["params"], timeout=30)
        print(f"Status: {r.status_code}")
        if r.status_code == 200:
            df = pd.read_csv(io.StringIO(r.text), low_memory=False)
            ref_col = next((col for col in df.columns if col.upper() in ["REF_AREA", "REFERENCE_AREA"]), None)
            val_col = next((col for col in df.columns if col.upper() in ["OBS_VALUE", "VALUE"]), None)
            time_col = next((col for col in df.columns if col.upper() in ["TIME_PERIOD", "TIME"]), None)
            print(f"[+] SUCCESS: {len(df)} rows across {df[ref_col].unique() if ref_col else []}")
            if ref_col and time_col and val_col:
                print(df[[ref_col, time_col, val_col]].head(3).to_string(index=False))
            break
        else:
            print(f"[-] Body: {r.text[:200]}")
    except Exception as e:
        print(f"[-] Exception: {e}")