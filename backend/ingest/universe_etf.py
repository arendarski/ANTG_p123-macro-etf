from __future__ import annotations

from backend.db.repository import DataRepository

# 20 OECD Member Country ETFs
# Format: (ticker, name, family, country_code, region, currency_code, dev_or_em, eff_from, is_benchmark)
COUNTRY_ETFS_SEED = [
    # --- North America (Developed) ---
    ("SPY",  "SPDR S&P 500 ETF Trust",          "SPDR",    "USA", "North America",    "USD", "DEV", "1993-01-22", True),
    ("EWC",  "iShares MSCI Canada ETF",         "iShares", "CAN", "North America",    "CAD", "DEV", "1996-03-12", False),

    # --- Developed Europe (OECD) ---
    ("EWG",  "iShares MSCI Germany ETF",        "iShares", "DEU", "Developed Europe", "EUR", "DEV", "1996-03-12", False),
    ("EWU",  "iShares MSCI United Kingdom ETF", "iShares", "GBR", "Developed Europe", "GBP", "DEV", "1996-03-12", False),
    ("EWQ",  "iShares MSCI France ETF",         "iShares", "FRA", "Developed Europe", "EUR", "DEV", "1996-03-12", False),
    ("EWL",  "iShares MSCI Switzerland ETF",    "iShares", "CHE", "Developed Europe", "CHF", "DEV", "1996-03-12", False),
    ("EWN",  "iShares MSCI Netherlands ETF",    "iShares", "NLD", "Developed Europe", "EUR", "DEV", "1996-03-12", False),
    ("EWP",  "iShares MSCI Spain ETF",          "iShares", "ESP", "Developed Europe", "EUR", "DEV", "1996-03-12", False),
    ("EWI",  "iShares MSCI Italy ETF",          "iShares", "ITA", "Developed Europe", "EUR", "DEV", "1996-03-12", False),
    ("EWD",  "iShares MSCI Sweden ETF",         "iShares", "SWE", "Developed Europe", "SEK", "DEV", "1996-03-12", False),
    ("ENOR", "iShares MSCI Norway ETF",         "iShares", "NOR", "Developed Europe", "NOK", "DEV", "2012-01-23", False),
    ("EDEN", "iShares MSCI Denmark ETF",        "iShares", "DNK", "Developed Europe", "DKK", "DEV", "2012-01-25", False),

    # --- Developed Asia-Pacific (OECD) ---
    ("EWJ",  "iShares MSCI Japan ETF",          "iShares", "JPN", "Developed APAC",   "JPY", "DEV", "1996-03-12", False),
    ("EWA",  "iShares MSCI Australia ETF",      "iShares", "AUS", "Developed APAC",   "AUD", "DEV", "1996-03-12", False),
    ("ENZL", "iShares MSCI New Zealand ETF",    "iShares", "NZL", "Developed APAC",   "NZD", "DEV", "2010-09-01", False),

    # --- OECD Emerging Markets ---
    ("EPOL", "iShares MSCI Poland ETF",         "iShares", "POL", "Emerging Markets", "PLN", "EM",  "2010-05-25", False),
    ("EWY",  "iShares MSCI South Korea ETF",    "iShares", "KOR", "Emerging Markets", "KRW", "EM",  "2000-05-09", False),
    ("EWW",  "iShares MSCI Mexico ETF",         "iShares", "MEX", "Emerging Markets", "MXN", "EM",  "1996-03-12", False),
    ("ECH",  "iShares MSCI Chile ETF",          "iShares", "CHL", "Emerging Markets", "CLP", "EM",  "2007-11-12", False),
    ("TUR",  "iShares MSCI Turkey ETF",         "iShares", "TUR", "Emerging Markets", "TRY", "EM",  "2008-03-26", False),
]

# 3 Global & Regional Benchmarks
BENCHMARK_ETFS_SEED = [
    ("ACWI", "iShares MSCI ACWI ETF",           "iShares", None,  "Global",           "USD"),
    ("VT",   "Vanguard Total World Stock ETF",  "Vanguard",None,  "Global",           "USD"),
    ("EFA",  "iShares MSCI EAFE ETF",           "iShares", None,  "Developed ex-US",  "USD"),
]


def seed_etf_universe(repo: DataRepository) -> list[str]:
    """
    Populates instruments and universe_membership in the database.
    Creates 3 universes:
      - 'COUNTRY_ETFS_ALL' (20 ETFs)
      - 'COUNTRY_ETFS_DEV' (15 Developed ETFs)
      - 'COUNTRY_ETFS_EM'  (5 OECD Emerging ETFs)
    Returns list of all 23 tickers (20 country ETFs + 3 benchmarks).
    """
    instruments: list[dict] = []
    memberships: list[dict] = []

    for (
        ticker,
        name,
        family,
        country_code,
        region,
        currency_code,
        dev_or_em,
        eff_from,
        is_bench,
    ) in COUNTRY_ETFS_SEED:
        instruments.append(
            {
                "ticker": ticker,
                "name": name,
                "asset_type": "COUNTRY_ETF",
                "family": family,
                "country_code": country_code,
                "region": region,
                "currency_code": currency_code,
                "is_benchmark": is_bench,
            }
        )
        # Add to the master ALL universe
        memberships.append(
            {
                "universe_id": "COUNTRY_ETFS_ALL",
                "ticker": ticker,
                "effective_from": eff_from,
                "effective_to": None,
            }
        )
        # Add to DEV or EM sub-universe
        sub_univ = "COUNTRY_ETFS_DEV" if dev_or_em == "DEV" else "COUNTRY_ETFS_EM"
        memberships.append(
            {
                "universe_id": sub_univ,
                "ticker": ticker,
                "effective_from": eff_from,
                "effective_to": None,
            }
        )

    for ticker, name, family, country_code, region, currency_code in BENCHMARK_ETFS_SEED:
        instruments.append(
            {
                "ticker": ticker,
                "name": name,
                "asset_type": "BENCHMARK",
                "family": family,
                "country_code": country_code,
                "region": region,
                "currency_code": currency_code,
                "is_benchmark": True,
            }
        )

    repo.upsert_instruments(instruments)
    repo.upsert_universe_membership(memberships)

    return [row[0] for row in COUNTRY_ETFS_SEED] + [row[0] for row in BENCHMARK_ETFS_SEED]