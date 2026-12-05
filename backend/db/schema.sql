-- 1. Tradable Instruments & Benchmarks
CREATE TABLE IF NOT EXISTS instruments (
    ticker VARCHAR PRIMARY KEY,
    name VARCHAR NOT NULL,
    asset_type VARCHAR NOT NULL,
    family VARCHAR,
    country_code VARCHAR(8),
    region VARCHAR,
    currency_code VARCHAR(8),
    commodity_code VARCHAR(32),
    sector_code INTEGER,
    industry_code INTEGER,
    is_benchmark BOOLEAN DEFAULT FALSE,
    cik VARCHAR(10),
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- 2. Point-in-Time Universe Membership
CREATE TABLE IF NOT EXISTS universe_membership (
    universe_id VARCHAR NOT NULL,
    ticker VARCHAR NOT NULL,
    effective_from DATE NOT NULL,
    effective_to DATE,
    PRIMARY KEY (universe_id, ticker, effective_from)
);

-- 3. Tiingo EOD Market Data
CREATE TABLE IF NOT EXISTS prices_eod (
    ticker VARCHAR NOT NULL,
    date DATE NOT NULL,
    open DOUBLE,
    high DOUBLE,
    low DOUBLE,
    close DOUBLE,
    volume BIGINT,
    adj_open DOUBLE,
    adj_high DOUBLE,
    adj_low DOUBLE,
    adj_close DOUBLE,
    adj_volume BIGINT,
    div_cash DOUBLE DEFAULT 0.0,
    split_factor DOUBLE DEFAULT 1.0,
    PRIMARY KEY (ticker, date)
);

CREATE INDEX IF NOT EXISTS idx_prices_date ON prices_eod (date);

-- 4. Point-in-Time Economic & Market Series (with grading)
CREATE TABLE IF NOT EXISTS series_pit (
    entity_type VARCHAR(16) NOT NULL,
    entity_id VARCHAR(16) NOT NULL,
    indicator VARCHAR(64) NOT NULL,
    obs_date DATE NOT NULL,
    available_date DATE NOT NULL,
    value DOUBLE,
    frequency VARCHAR(2),
    source VARCHAR(32),
    source_series_id VARCHAR(64),
    grading INTEGER DEFAULT 2,         -- 1 = True Vintage / Unrevised / Live, 2 = Lagged Fallback
    PRIMARY KEY (entity_type, entity_id, indicator, obs_date, available_date)
);

-- 5. Indicator Catalog
CREATE TABLE IF NOT EXISTS series_catalog (
    indicator VARCHAR PRIMARY KEY,
    category VARCHAR,
    description VARCHAR,
    unit VARCHAR,
    default_lag_days INTEGER,
    higher_is_better BOOLEAN DEFAULT TRUE
);

-- 6. App State Tables
CREATE TABLE IF NOT EXISTS saved_screens (
    screen_id VARCHAR PRIMARY KEY,
    name VARCHAR NOT NULL,
    description VARCHAR DEFAULT '',
    config_json VARCHAR NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS ranking_systems (
    rank_id VARCHAR PRIMARY KEY,
    name VARCHAR NOT NULL,
    target_asset_type VARCHAR DEFAULT 'COUNTRY_ETF',
    spec_json VARCHAR NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS backtest_runs (
    run_id VARCHAR PRIMARY KEY,
    screen_id VARCHAR,
    as_of_start DATE NOT NULL,
    as_of_end DATE NOT NULL,
    stats_json VARCHAR NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);