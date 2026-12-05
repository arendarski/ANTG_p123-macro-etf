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

# Exact 13 dimensions with G1 (YoY Growth Rate) at dimension 12:
# 1:Q, 2:Y, 3:COUNTRIES, 4:S1, 5:S1, 6:B1GQ, 7-11:empty, 12:G1, 13:empty
url = f"{OECD_BASE_URL}/OECD.SDD.NAD,DSD_NAMAIN1@DF_QNA/Q.Y.{COUNTRIES}.S1.S1.B1GQ......G1."
params = {"startPeriod": "2023-Q1", "dimensionAtObservation": "AllDimensions"}

print(f"Testing URL:\n{url}\n")
r = requests.get(url, headers=HEADERS, params=params, timeout=30)
print(f"Status Code: {r.status_code}")

if r.status_code == 200:
    df = pd.read_csv(io.StringIO(r.text), low_memory=False)
    ref_col = next((c for c in df.columns if c.upper() in ["REF_AREA", "REFERENCE_AREA"]), None)
    time_col = next((c for c in df.columns if c.upper() in ["TIME_PERIOD", "TIME"]), None)
    val_col = next((c for c in df.columns if c.upper() in ["OBS_VALUE", "VALUE"]), None)
    
    print(f"\n[+] SUCCESS: Downloaded {len(df)} rows across {df[ref_col].unique() if ref_col else []}")
    if ref_col and time_col and val_col:
        print("\nLatest GDP YoY % observations:")
        # Show latest 2 quarters per country
        df["val"] = pd.to_numeric(df[val_col], errors="coerce")
        latest = df.sort_values(time_col, ascending=False).groupby(ref_col).head(2)
        print(latest[[ref_col, time_col, "val"]].to_string(index=False))
else:
    print(f"[-] Body: {r.text[:300]}")