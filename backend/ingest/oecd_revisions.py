from __future__ import annotations

import io
import time
from datetime import date, timedelta
import numpy as np
import pandas as pd

from backend.db.repository import DataRepository
from backend.ingest.oecd import _detect_csv_sep, _get_with_retry, parse_period_to_obs_date

REV_DATA_URL = (
    "https://sdmx.oecd.org/public/rest/data/"
    "OECD.SDD.STES,DSD_STES_REVISIONS@DF_STES_REVISIONS"
)


def generate_editions(start_year: int, end_date: date | None = None) -> list[str]:
    end_dt = end_date or date.today()
    editions: list[str] = []
    for y in range(start_year, end_dt.year + 1):
        max_m = end_dt.month if y == end_dt.year else 12
        for m in range(1, max_m + 1):
            editions.append(f"{y}{m:02d}")
    return editions


def edition_to_available_date(ed_str: str) -> date:
    y, m = int(ed_str[:4]), int(ed_str[4:6])
    eom = date(y, 12, 31) if m == 12 else (date(y, m + 1, 1) - timedelta(days=1))
    return min(eom, date.today())


def _fetch_revisions_chunked(
    countries: list[str],
    freq_filter: str,
    measure: str,
    unit_filter: str,
    activity_filter: str,
    editions: list[str],
    start_obs_period: str,
    chunk_size: int = 48,
) -> pd.DataFrame:
    c_str = "+".join(countries)
    frames: list[pd.DataFrame] = []

    for i in range(0, len(editions), chunk_size):
        ed_chunk = editions[i : i + chunk_size]
        filter_expr = f"{c_str}.{freq_filter}.{measure}.{unit_filter}.{activity_filter}.{'+'.join(ed_chunk)}"
        url = f"{REV_DATA_URL}/{filter_expr}"

        resp = _get_with_retry(
            url,
            params={"startPeriod": start_obs_period, "dimensionAtObservation": "AllDimensions"},
            timeout=90,
        )
        if resp.status_code == 404:
            continue
        if resp.status_code != 200:
            raise RuntimeError(
                f"OECD DF_STES_REVISIONS error HTTP {resp.status_code} for {measure} "
                f"editions {ed_chunk[0]}..{ed_chunk[-1]}: {resp.text[:200]}"
            )

        sep = _detect_csv_sep(resp.text)
        df = pd.read_csv(io.StringIO(resp.text), sep=sep, low_memory=False)
        if not df.empty:
            frames.append(df)
        time.sleep(1.5)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _prepare_raw_revisions(df: pd.DataFrame, prefer_monthly: bool = True) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    df = df.dropna(subset=["REF_AREA", "FREQ", "TIME_PERIOD", "OBS_VALUE", "EDITION"]).copy()
    df["value"] = pd.to_numeric(df["OBS_VALUE"], errors="coerce")
    df = df.dropna(subset=["value"]).copy()

    if "UNIT_MULT" in df.columns:
        mult = pd.to_numeric(df["UNIT_MULT"], errors="coerce").fillna(0.0)
        df["scaled_value"] = df["value"] * (10.0 ** mult)
    else:
        df["scaled_value"] = df["value"]

    df["EDITION"] = df["EDITION"].astype(str).str.strip()
    df["REF_AREA"] = df["REF_AREA"].astype(str).str.strip()
    df["FREQ"] = df["FREQ"].astype(str).str.strip()
    df["MEASURE"] = df["MEASURE"].astype(str).str.strip()
    df["obs_date"] = [
        parse_period_to_obs_date(p, f) for p, f in zip(df["TIME_PERIOD"], df["FREQ"])
    ]
    df = df.dropna(subset=["obs_date"]).copy()

    if prefer_monthly and {"M", "Q"}.issubset(set(df["FREQ"].unique())):
        df["_freq_prio"] = np.where(df["FREQ"] == "M", 0, 1)
        best_freq = (
            df.groupby(["REF_AREA", "MEASURE", "EDITION"], as_index=False)["_freq_prio"]
            .min()
            .rename(columns={"_freq_prio": "_best_prio"})
        )
        df = df.merge(best_freq, on=["REF_AREA", "MEASURE", "EDITION"], how="inner")
        df = df[df["_freq_prio"] == df["_best_prio"]].drop(columns=["_freq_prio", "_best_prio"])

    return df


def _compress_vintage_transitions(
    df: pd.DataFrame,
    indicator: str,
    source_series_id: str,
    min_obs_date: date,
    tol: float = 1e-4,
) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()

    sub = df[df["obs_date"] >= min_obs_date].copy()
    if sub.empty:
        return pd.DataFrame()

    sub = sub.sort_values(["REF_AREA", "obs_date", "EDITION"]).drop_duplicates(
        subset=["REF_AREA", "obs_date", "EDITION"], keep="last"
    )

    kept_rows: list[dict] = []
    for (cc, obs_dt), grp in sub.groupby(["REF_AREA", "obs_date"], sort=False):
        prev_val: float | None = None
        freq_val = str(grp["FREQ"].iloc[-1])
        for row in grp.itertuples(index=False):
            val = float(row.out_val)
            if prev_val is None or abs(val - prev_val) > tol:
                kept_rows.append({
                    "entity_type": "COUNTRY",
                    "entity_id": cc,
                    "indicator": indicator,
                    "obs_date": obs_dt,
                    "available_date": edition_to_available_date(str(row.EDITION)),
                    "value": val,
                    "frequency": freq_val,
                    "source": "OECD_REV",
                    "source_series_id": source_series_id,
                    "grading": 1,
                })
                prev_val = val

    return pd.DataFrame(kept_rows)


def _compute_yoy_within_editions(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    work = df.drop_duplicates(subset=["REF_AREA", "EDITION", "obs_date"], keep="last").copy()
    work["_ym"] = work["obs_date"].apply(lambda d: (d.year, d.month))
    prev = work[["REF_AREA", "EDITION", "_ym", "scaled_value"]].copy()
    prev["_ym"] = prev["_ym"].apply(lambda ym: (ym[0] + 1, ym[1]))
    prev = prev.rename(columns={"scaled_value": "val_prev"})

    merged = work.merge(prev, on=["REF_AREA", "EDITION", "_ym"], how="inner")
    merged = merged[merged["val_prev"].abs() > 1e-9].copy()
    merged["out_val"] = ((merged["scaled_value"] - merged["val_prev"]) / merged["val_prev"].abs()) * 100.0
    return merged


def _compute_qoq_within_editions(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    work = df[df["FREQ"] == "Q"].drop_duplicates(subset=["REF_AREA", "EDITION", "obs_date"], keep="last").copy()
    work["_ym"] = work["obs_date"].apply(lambda d: (d.year, d.month))
    prev = work[["REF_AREA", "EDITION", "_ym", "scaled_value"]].copy()
    prev["_ym"] = prev["_ym"].apply(
        lambda ym: (ym[0] + 1, 3) if ym[1] == 12 else (ym[0], ym[1] + 3)
    )
    prev = prev.rename(columns={"scaled_value": "val_prev"})

    merged = work.merge(prev, on=["REF_AREA", "EDITION", "_ym"], how="inner")
    merged = merged[merged["val_prev"].abs() > 1e-9].copy()
    merged["out_val"] = ((merged["scaled_value"] - merged["val_prev"]) / merged["val_prev"].abs()) * 100.0
    return merged


def sync_oecd_revisions(
    repo: DataRepository,
    countries: list[str],
    start_year: int = 2014,
    only_recent_editions: int | None = None,
    resume: bool = False,
) -> dict[str, int]:
    all_eds = generate_editions(start_year)
    if only_recent_editions:
        editions = all_eds[-only_recent_editions:]
        today = date.today()
        min_obs_date = date(today.year - 1, 1, 1)
        start_obs_period = f"{today.year - 2}-01"
    else:
        editions = all_eds
        min_obs_date = date(start_year, 1, 1)
        start_obs_period = f"{start_year - 1}-01"

    existing_inds: set[str] = set()
    if resume:
        cov = repo.get_series_coverage_summary()
        if not cov.empty:
            existing_inds = set(cov[cov["best_grade"] == 1]["indicator"].unique().tolist())

    counts: dict[str, int] = {}

    # 1. B1GQ_Q -> GDP_YoY & GDP_QoQ
    if resume and {"GDP_YoY", "GDP_QoQ"}.issubset(existing_inds):
        print("[Rev 1/6] Skipping B1GQ_Q (GDP_YoY & GDP_QoQ already present)")
    else:
        print(f"[Rev 1/6] Fetching B1GQ_Q ({len(editions)} editions -> GDP_YoY & GDP_QoQ)...")
        raw_gdp = _prepare_raw_revisions(
            _fetch_revisions_chunked(countries, "Q", "B1GQ_Q", "XDC", "_T", editions, start_obs_period)
        )
        gdp_yoy = _compress_vintage_transitions(
            _compute_yoy_within_editions(raw_gdp), "GDP_YoY", "DF_STES_REVISIONS:B1GQ_Q_YOY", min_obs_date
        )
        gdp_qoq = _compress_vintage_transitions(
            _compute_qoq_within_editions(raw_gdp), "GDP_QoQ", "DF_STES_REVISIONS:B1GQ_Q_QOQ", min_obs_date
        )
        counts["GDP_YoY"] = repo.insert_revision_vintages(gdp_yoy)
        counts["GDP_QoQ"] = repo.insert_revision_vintages(gdp_qoq)
        print(f"          -> GDP_YoY: {counts['GDP_YoY']} vintages | GDP_QoQ: {counts['GDP_QoQ']} vintages")
        time.sleep(2.0)

    # 2. PRVM (BTE) -> IndProd_YoY
    if resume and "IndProd_YoY" in existing_inds:
        print("[Rev 2/6] Skipping PRVM[BTE] (IndProd_YoY already present)")
    else:
        print(f"[Rev 2/6] Fetching PRVM[BTE] ({len(editions)} editions -> IndProd_YoY)...")
        raw_prvm = _prepare_raw_revisions(
            _fetch_revisions_chunked(countries, "", "PRVM", "IX", "BTE", editions, start_obs_period)
        )
        indprod_yoy = _compress_vintage_transitions(
            _compute_yoy_within_editions(raw_prvm), "IndProd_YoY", "DF_STES_REVISIONS:PRVM_BTE_YOY", min_obs_date
        )
        counts["IndProd_YoY"] = repo.insert_revision_vintages(indprod_yoy)
        print(f"          -> IndProd_YoY: {counts['IndProd_YoY']} vintages")
        time.sleep(2.0)

    # 3. UNEMP -> UnempRate
    if resume and "UnempRate" in existing_inds:
        print("[Rev 3/6] Skipping UNEMP (UnempRate already present)")
    else:
        print(f"[Rev 3/6] Fetching UNEMP ({len(editions)} editions -> UnempRate)...")
        raw_unemp = _prepare_raw_revisions(
            _fetch_revisions_chunked(countries, "", "UNEMP", "PT_LF", "_T", editions, start_obs_period)
        )
        if not raw_unemp.empty:
            raw_unemp["out_val"] = raw_unemp["value"]
        unemp = _compress_vintage_transitions(
            raw_unemp, "UnempRate", "DF_STES_REVISIONS:UNEMP", min_obs_date
        )
        counts["UnempRate"] = repo.insert_revision_vintages(unemp)
        print(f"          -> UnempRate: {counts['UnempRate']} vintages")
        time.sleep(2.0)

    # 4. CP -> CPI_YoY (17 countries)
    if resume and "CPI_YoY" in existing_inds:
        print("[Rev 4/6] Skipping CP (CPI_YoY already present)")
    else:
        print(f"[Rev 4/6] Fetching CP ({len(editions)} editions -> CPI_YoY [17 countries])...")
        raw_cp = _prepare_raw_revisions(
            _fetch_revisions_chunked(countries, "", "CP", "IX", "_Z", editions, start_obs_period)
        )
        cpi_yoy = _compress_vintage_transitions(
            _compute_yoy_within_editions(raw_cp), "CPI_YoY", "DF_STES_REVISIONS:CP_YOY", min_obs_date
        )
        counts["CPI_YoY"] = repo.insert_revision_vintages(cpi_yoy)
        print(f"          -> CPI_YoY: {counts['CPI_YoY']} vintages")
        time.sleep(2.0)

    # 5. LI_AA -> OECD_CLI
    if resume and "OECD_CLI" in existing_inds:
        print("[Rev 5/6] Skipping LI_AA (OECD_CLI already present)")
    else:
        print(f"[Rev 5/6] Fetching LI_AA ({len(editions)} editions -> OECD_CLI)...")
        raw_cli = _prepare_raw_revisions(
            _fetch_revisions_chunked(countries, "M", "LI_AA", "IX", "_T", editions, start_obs_period)
        )
        if not raw_cli.empty:
            raw_cli["out_val"] = raw_cli["value"]
        cli = _compress_vintage_transitions(
            raw_cli, "OECD_CLI", "DF_STES_REVISIONS:LI_AA", min_obs_date
        )
        counts["OECD_CLI"] = repo.insert_revision_vintages(cli)
        print(f"          -> OECD_CLI: {counts['OECD_CLI']} vintages")
        time.sleep(2.0)

    # 6. CA & B1GQ_V -> CurrAcct%GDP
    if resume and "CurrAcct%GDP" in existing_inds:
        print("[Rev 6/6] Skipping CA & B1GQ_V (CurrAcct%GDP already present)")
    else:
        print(f"[Rev 6/6] Fetching CA & B1GQ_V ({len(editions)} editions -> CurrAcct%GDP)...")
        raw_ca_gdp = _prepare_raw_revisions(
            _fetch_revisions_chunked(countries, "Q", "CA+B1GQ_V", "XDC", "_T", editions, start_obs_period)
        )
        if not raw_ca_gdp.empty:
            ca_df = raw_ca_gdp[raw_ca_gdp["MEASURE"] == "CA"][
                ["REF_AREA", "FREQ", "EDITION", "obs_date", "scaled_value"]
            ].rename(columns={"scaled_value": "ca_val"})
            gdpv_df = raw_ca_gdp[raw_ca_gdp["MEASURE"] == "B1GQ_V"][
                ["REF_AREA", "EDITION", "obs_date", "scaled_value"]
            ].rename(columns={"scaled_value": "gdpv_val"})
            merged_ca = ca_df.merge(gdpv_df, on=["REF_AREA", "EDITION", "obs_date"], how="inner")
            merged_ca = merged_ca[merged_ca["gdpv_val"].abs() > 1e-9].copy()
            merged_ca["out_val"] = (merged_ca["ca_val"] / merged_ca["gdpv_val"]) * 100.0
        else:
            merged_ca = pd.DataFrame()

        curr_acct = _compress_vintage_transitions(
            merged_ca, "CurrAcct%GDP", "DF_STES_REVISIONS:CA_DIV_B1GQ_V", min_obs_date
        )
        counts["CurrAcct%GDP"] = repo.insert_revision_vintages(curr_acct)
        print(f"          -> CurrAcct%GDP: {counts['CurrAcct%GDP']} vintages")

    return counts