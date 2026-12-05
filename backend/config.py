from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

load_dotenv(BASE_DIR / ".env")

DB_PATH = Path(os.getenv("P123_DB_PATH", DATA_DIR / "p123.duckdb"))

TIINGO_API_KEY = os.getenv("TIINGO_API_KEY", "")
TIINGO_BASE_URL = "https://api.tiingo.com/tiingo/daily"

FRED_API_KEY = os.getenv("FRED_API_KEY", "")
FRED_BASE_URL = "https://api.stlouisfed.org/fred"

DEFAULT_PRICE_START_DATE = os.getenv("DEFAULT_PRICE_START_DATE", "2015-01-01")
DEFAULT_BENCHMARK_TICKER = "ACWI"