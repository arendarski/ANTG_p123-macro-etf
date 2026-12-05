from __future__ import annotations

import io
import json
import time
from datetime import date, timedelta
from pathlib import Path
from typing import Any
import pandas as pd
import requests

from backend.db.repository import DataRepository

CATALOG_PATH = Path(__file__).resolve().parent / "oecd_catalog.json"
OECD_BASE_URL = "https://sdmx.oecd.org/public/rest/data"

HEADERS = {
    "Accept": "application/vnd.sdmx.data+csv; charset=utf-8; version=2",
    "Accept-Encoding": "gzip, deflate",
    "Accept-Language": "en",
    "User-Agent": "P123MacroScreener/1.0",
}


def load_oecd_catalog() -> list[dict[str, Any]]:
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))


def parse_period_to_obs_date(period_str: str, freq: str) -> date | None:
    try:
        s = str(period_str).strip()
        if freq == "M" or ("-" in s and len(s) >= 7 and "Q" not in s):
            if len(s) >= 7 and s[4] == "-":
                dt = pd.to_datetime(s[:7], format="%Y-%m")
            else:
                dt = pd.to_datetime(s)
            next_month = dt.replace(day=28) + timedelta(days=4)
            return (next_month - timedelta(days=next_month.day)).date()
        elif freq == "Q" or "Q" in s:
            parts = s.replace("-", "").split("Q")
            year = int(parts[0])
            qtr = int(parts[1])
            qtr_end_months = {1: (3, 31), 2: (6, 30), 3: (9, 30), 4: (12, 31)}
            m, d = qtr_end_months[qtr]
            return date(year, m, d)
        elif len(s) == 4 and s.isdigit():
            return date(int(s), 12, 31)
        else:
            return pd.to_datetime(s).date()
    except Exception:
        return None


def _shift_start_period_back_1y(start_period: str) -> str:
    year = int(start_period[:4]) - 1
    return f"{year}{start_period[4:]}"


def _detect_csv_sep(text: str) -> str:
    first_line = text.splitlines()[0] if text else ""
    for prefix in ("STRUCTURE", "DATAFLOW"):
        if first_line.startswith(prefix) and len(first_line) > len(prefix):
            ch = first_line[len(prefix)]
            if ch in (",", ";", "\t"):
                return ch
    return ";" if first_line.count(";") > first_line.count(",") else ","


def _get_with_retry(
    url: str,
    params: dict[str, Any],
    timeout: int = 60,
    max_retries: int = 5,
) -> requests.Response:
    resp = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(url, headers=HEADERS, params=params, timeout=timeout)
        except requests.RequestException as ex:
            if attempt < max_retries:
                wait_s = 3 * attempt
                print(f"       [Network error: {ex}] retrying in {wait_s}s...")
                time.sleep(wait_s)
                continue
            raise

        if resp.status_code in (200, 404):
            return resp
        if resp.status_code == 429 and attempt < max_retries:
            retry_after = resp.headers.get("Retry-After")
            wait_s = int(retry_after) if (retry_after and retry_after.isdigit()) else (15 * attempt)
            print(f"       [HTTP 429 Rate Limit] waiting {wait_s}s...")
            time.sleep(wait_s)
            continue
        if resp.status_code in (500, 502, 503, 504) and attempt < max_retries:
            wait_s = 3 * attempt
            print(f"       [HTTP {resp.status_code}] retrying in {wait_s}s...")
            time.sleep(wait_s)
            continue
        return resp
    assert resp is not None
    return resp


def fetch_oecd_dataset(
    item: dict[str, Any],
    countries: list[str],
    start_period: str = "2015-01",
    timeout: int = 60,
) -> pd.DataFrame:
    target_countries = item.get("countries_override") or countries
    if not target_countries:
        return pd.DataFrame()

    agency = item["agency"]
    dataflow = item["dataflow"]
    filter_expr = item["filter_template"].replace("{COUNTRIES}", "+".join(target_countries))
    url = f"{OECD_BASE_URL}/{agency},{dataflow}/{filter_expr}"
    freq = item["frequency"]

    base_start = item.get("start_period_override") or start_period
    effective_start = (
        _shift_start_period_back_1y(base_start)
        if item.get("compute_yoy", False)
        else base_start
    )

    req_start = effective_start
    if freq == "Q":
        year = effective_start.split("-")[0]
        req_start = f"{year}-Q1"
    elif freq == "A":
        req_start = effective_start.split("-")[0]

    params: dict[str, Any] = {
        "startPeriod": req_start,
        "dimensionAtObservation": "AllDimensions",
    }
    if item.get("end_period_override"):
        params["endPeriod"] = item["end_period_override"]

    resp = _get_with_retry(url, params=params, timeout=timeout)
    if resp.status_code == 404:
        print(f"       [!] OECD 404 for {item['indicator']}")
        return pd.DataFrame()
    if resp.status_code != 200:
        raise RuntimeError(
            f"OECD HTTP {resp.status_code} for {item['indicator']} ({dataflow}): {resp.text[:200]}"
        )

    sep = _detect_csv_sep(resp.text)
    df = pd.read_csv(io.StringIO(resp.text), sep=sep, low_memory=False)
    if df.empty:
        return pd.DataFrame()

    ref_col = next((c for c in df.columns if c.upper() in ["REF_AREA", "REFERENCE_AREA"]), None)
    time_col = next((c for c in df.columns if c.upper() in ["TIME_PERIOD", "TIME"]), None)
    val_col = next((c for c in df.columns if c.upper() in ["OBS_VALUE", "VALUE"]), None)

    if not (ref_col and time_col and val_col):
        return pd.DataFrame()

    df = df.dropna(subset=[ref_col, time_col, val_col]).copy()
    df["value"] = pd.to_numeric(df[val_col], errors="coerce")
    df = df.dropna(subset=["value"]).copy()

    df["obs_date"] = df[time_col].apply(lambda p: parse_period_to_obs_date(p, freq))
    df = df.dropna(subset=["obs_date"]).copy()

    if item.get("compute_yoy", False):
        df = df.sort_values([ref_col, "obs_date"]).drop_duplicates(subset=[ref_col, "obs_date"], keep="last")
        df["_ym_key"] = df["obs_date"].apply(lambda d: (d.year, d.month))
        prev_lookup = df[[ref_col, "_ym_key", "value"]].copy()
        prev_lookup["_ym_key"] = prev_lookup["_ym_key"].apply(lambda ym: (ym[0] + 1, ym[1]))
        prev_lookup = prev_lookup.rename(columns={"value": "val_prev"})

        df = df.merge(prev_lookup, on=[ref_col, "_ym_key"], how="inner")
        df = df[df["val_prev"].abs() > 1e-9].copy()
        df["value"] = ((df["value"] - df["val_prev"]) / df["val_prev"].abs()) * 100.0
        df = df.drop(columns=["_ym_key", "val_prev"])

        min_obs_dt = parse_period_to_obs_date(base_start, freq)
        if min_obs_dt is not None:
            df = df[df["obs_date"] >= date(min_obs_dt.year, min_obs_dt.month, 1)].copy()

    pub_lag = item.get("pub_lag_days", 30)
    df["available_date"] = df["obs_date"].apply(lambda d: d + timedelta(days=pub_lag))

    df["entity_type"] = "COUNTRY"
    df["entity_id"] = df[ref_col].astype(str)
    df["indicator"] = item["indicator"]
    df["frequency"] = freq
    df["source"] = "OECD"
    df["source_series_id"] = f"{dataflow}:{item.get('measure_code', '')}"
    df["grading"] = int(item.get("grading", 2))

    cols = [
        "entity_type",
        "entity_id",
        "indicator",
        "obs_date",
        "available_date",
        "value",
        "frequency",
        "source",
        "source_series_id",
        "grading",
    ]
    return df[cols].drop_duplicates(subset=["entity_type", "entity_id", "indicator", "obs_date", "available_date"])


def sync_oecd_macro(
    repo: DataRepository,
    countries: list[str],
    start_period: str = "2015-01",
    delay_sec: float = 1.5,
    live_mode: bool = False,
) -> dict[str, int]:
    catalog = load_oecd_catalog()
    results: dict[str, int] = {}

    for idx, item in enumerate(catalog, start=1):
        indicator = item["indicator"]
        print(f"[Catalog {idx}/{len(catalog)}] Fetching {indicator:12s} ({item['description']})...")
        df = fetch_oecd_dataset(item, countries, start_period=start_period)
        if not df.empty:
            inserted = repo.upsert_series_pit(df, live_mode=live_mode)
            results[indicator] = results.get(indicator, 0) + inserted
            countries_count = df["entity_id"].nunique()
            print(f"       -> Synced {inserted:4d} new/revised observations across {countries_count} countries")
        else:
            print("       -> [0 rows returned]")
            results.setdefault(indicator, 0)

        time.sleep(delay_sec)

    return results