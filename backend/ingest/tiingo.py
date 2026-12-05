from __future__ import annotations

import time
from datetime import date, timedelta
import pandas as pd
import requests

from backend.config import TIINGO_API_KEY, TIINGO_BASE_URL, DEFAULT_PRICE_START_DATE
from backend.db.repository import DataRepository


def _fetch_tiingo_json(
    ticker: str,
    start_date: str,
    end_date: str,
    max_retries: int = 4,
) -> list[dict]:
    if not TIINGO_API_KEY:
        raise RuntimeError("TIINGO_API_KEY is missing. Add it to your .env file.")

    url = f"{TIINGO_BASE_URL}/{ticker}/prices"
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Token {TIINGO_API_KEY}",
    }
    params = {
        "startDate": start_date,
        "endDate": end_date,
        "resampleFreq": "daily",
    }

    for attempt in range(1, max_retries + 1):
        resp = requests.get(url, headers=headers, params=params, timeout=30)
        if resp.status_code == 200:
            return resp.json()
        if resp.status_code == 429:
            wait_s = 20 * attempt
            print(f"  [429 Rate Limit] {ticker}: sleeping {wait_s}s...")
            time.sleep(wait_s)
            continue
        if resp.status_code == 404:
            print(f"  [404 Not Found] {ticker} on Tiingo")
            return []
        if attempt == max_retries:
            resp.raise_for_status()
        time.sleep(2 * attempt)
    return []


def sync_ticker_prices(
    repo: DataRepository,
    ticker: str,
    start_date: str = DEFAULT_PRICE_START_DATE,
    end_date: str | None = None,
    incremental: bool = True,
) -> int:
    end_dt = end_date or date.today().isoformat()
    fetch_start = start_date

    if incremental:
        last_dt = repo.get_last_price_date(ticker)
        if last_dt is not None:
            next_dt = last_dt + timedelta(days=1)
            if next_dt.isoformat() > end_dt:
                return 0
            fetch_start = next_dt.isoformat()

    records = _fetch_tiingo_json(ticker, fetch_start, end_dt)
    if not records:
        return 0

    df = pd.DataFrame.from_records(records)
    df["ticker"] = ticker
    df["date"] = pd.to_datetime(df["date"]).dt.date

    cols = [
        "ticker",
        "date",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "adjOpen",
        "adjHigh",
        "adjLow",
        "adjClose",
        "adjVolume",
        "divCash",
        "splitFactor",
    ]
    df = df[cols].rename(
        columns={
            "adjOpen": "adj_open",
            "adjHigh": "adj_high",
            "adjLow": "adj_low",
            "adjClose": "adj_close",
            "adjVolume": "adj_volume",
            "divCash": "div_cash",
            "splitFactor": "split_factor",
        }
    )

    return repo.upsert_prices(ticker, df)


def sync_all_prices(
    repo: DataRepository,
    tickers: list[str],
    start_date: str = DEFAULT_PRICE_START_DATE,
    end_date: str | None = None,
    incremental: bool = True,
    delay_sec: float = 0.4,
) -> dict[str, int]:
    counts: dict[str, int] = {}
    for idx, ticker in enumerate(tickers, start=1):
        inserted = sync_ticker_prices(
            repo=repo,
            ticker=ticker,
            start_date=start_date,
            end_date=end_date,
            incremental=incremental,
        )
        counts[ticker] = inserted
        print(f"[{idx:2d}/{len(tickers)}] {ticker:5s} -> {inserted:4d} rows synced")
        if idx < len(tickers) and inserted > 0:
            time.sleep(delay_sec)
    return counts