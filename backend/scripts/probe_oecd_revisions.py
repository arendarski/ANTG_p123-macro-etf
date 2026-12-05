from __future__ import annotations

import io
import time
from datetime import date
import pandas as pd
import requests

from backend.db.repository import DuckDBRepository

STRUCT_URL = (
    "https://sdmx.oecd.org/public/rest/dataflow/"
    "OECD.SDD.STES/DSD_STES_REVISIONS@DF_STES_REVISIONS"
)
DATA_URL = (
    "https://sdmx.oecd.org/public/rest/data/"
    "OECD.SDD.STES,DSD_STES_REVISIONS@DF_STES_REVISIONS"
)

STRUCT_HEADERS = {
    "Accept": "application/vnd.sdmx.structure+json; charset=utf-8; version=1.0",
    "Accept-Encoding": "gzip, deflate",
    "Accept-Language": "en",
    "User-Agent": "P123MacroScreener/1.0",
}

DATA_HEADERS = {
    "Accept": "application/vnd.sdmx.data+csv; charset=utf-8; version=2",
    "Accept-Encoding": "gzip, deflate",
    "Accept-Language": "en",
    "User-Agent": "P123MacroScreener/1.0",
}


def inspect_structure() -> tuple[list[str], dict[str, dict[str, str]]]:
    print("1. Fetching DSD_STES_REVISIONS structure & codelists...")
    resp = requests.get(
        STRUCT_URL,
        headers=STRUCT_HEADERS,
        params={"references": "all", "detail": "referencepartial"},
        timeout=45,
    )
    resp.raise_for_status()
    payload = resp.json()

    data_node = payload.get("data", payload)
    codelists_raw = data_node.get("codelists", [])
    ds_list = data_node.get("dataStructures", [])

    codelist_by_full: dict[str, dict[str, str]] = {}
    codelist_by_id: dict[str, dict[str, str]] = {}
    for cl in codelists_raw:
        ag = cl.get("agencyID", "")
        cl_id = cl.get("id", "")
        codes = {}
        for c in cl.get("codes", []):
            cid = c.get("id", "")
            cname = c.get("name", "") or (c.get("names", {}) or {}).get("en", "")
            codes[cid] = cname
        codelist_by_full[f"{ag}:{cl_id}"] = codes
        codelist_by_id[cl_id] = codes

    dim_order: list[str] = []
    dim_codes: dict[str, dict[str, str]] = {}

    if ds_list:
        dims = (
            ds_list[0]
            .get("dataStructureComponents", {})
            .get("dimensionList", {})
            .get("dimensions", [])
        )
        dims = sorted(dims, key=lambda d: d.get("position", 0))
        for d in dims:
            did = d.get("id", "")
            enum_urn = d.get("localRepresentation", {}).get("enumeration", "") or ""
            full_ref = enum_urn.split("=")[-1].split("(")[0] if "=" in enum_urn else ""
            short_ref = full_ref.split(":")[-1]
            matched_codes = codelist_by_full.get(full_ref) or codelist_by_id.get(short_ref, {})
            dim_order.append(did)
            dim_codes[did] = matched_codes

    return dim_order, dim_codes


def probe_measures(
    countries: list[str],
    dim_order: list[str],
    dim_codes: dict[str, dict[str, str]],
) -> None:
    current_ym = date.today().strftime("%Y%m")
    ed_codes = sorted(k for k in dim_codes.get("EDITION", {}).keys() if k <= current_ym)
    latest_eds = ed_codes[-4:] if len(ed_codes) >= 4 else ed_codes
    ed_str = "+".join(latest_eds)
    c_str = "+".join(countries)

    measures = dim_codes.get("MEASURE", {})
    print(f"\n2. Probing {len(measures)} measures across {len(countries)} countries (editions: {latest_eds})...")
    print(
        f"{'MEASURE':10s} | {'FREQ':4s} | {'ROWS':5s} | {'CTRY':4s} | {'MAX_ED':6s} | {'MAX_PER':7s} | {'UNITS':10s} | {'MISSING COUNTRIES'}"
    )
    print("-" * 110)

    for m in measures.keys():
        parts = []
        for d in dim_order:
            if d == "REF_AREA":
                parts.append(c_str)
            elif d == "MEASURE":
                parts.append(m)
            elif d == "EDITION":
                parts.append(ed_str)
            else:
                parts.append("")
        filter_expr = ".".join(parts)
        url = f"{DATA_URL}/{filter_expr}"

        try:
            resp = requests.get(
                url,
                headers=DATA_HEADERS,
                params={"startPeriod": "2025-01", "dimensionAtObservation": "AllDimensions"},
                timeout=35,
            )
            if resp.status_code == 404:
                print(f"{m:10s} | {'-':4s} | {'0':5s} | {'0':4s} | {'-':6s} | {'-':7s} | {'-':10s} | 404 NoResults")
                continue
            if resp.status_code != 200:
                print(f"{m:10s} | {'-':4s} | {'ERR':5s} | {'-':4s} | {'-':6s} | {'-':7s} | {'-':10s} | HTTP {resp.status_code}")
                continue

            df = pd.read_csv(io.StringIO(resp.text), low_memory=False)
            if df.empty:
                print(f"{m:10s} | {'-':4s} | {'0':5s} | {'0':4s} | {'-':6s} | {'-':7s} | {'-':10s} | Empty CSV")
                continue

            found = set(df["REF_AREA"].dropna().astype(str).unique())
            missing = sorted(set(countries) - found)
            freqs = ",".join(sorted(df["FREQ"].dropna().astype(str).unique())) if "FREQ" in df.columns else "?"
            units = ",".join(sorted(df["UNIT_MEASURE"].dropna().astype(str).unique())) if "UNIT_MEASURE" in df.columns else "?"
            max_ed = str(df["EDITION"].max()) if "EDITION" in df.columns else "?"
            max_per = str(df["TIME_PERIOD"].max()) if "TIME_PERIOD" in df.columns else "?"
            miss_str = "ALL PRESENT" if not missing else ",".join(missing)
            print(
                f"{m:10s} | {freqs:4s} | {len(df):5d} | {len(found):4d} | {max_ed:6s} | {max_per:7s} | {units[:10]:10s} | {miss_str}"
            )
        except Exception as ex:
            print(f"{m:10s} | {'-':4s} | {'ERR':5s} | {'-':4s} | {'-':6s} | {'-':7s} | {'-':10s} | {ex}")

        time.sleep(0.3)


def main() -> None:
    repo = DuckDBRepository()
    countries = repo.get_country_codes(asset_type="COUNTRY_ETF")
    print(f"Probing DF_STES_REVISIONS for {len(countries)} countries: {countries}")

    dim_order, dim_codes = inspect_structure()
    probe_measures(countries, dim_order, dim_codes)


if __name__ == "__main__":
    main()