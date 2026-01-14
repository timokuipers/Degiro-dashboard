"""
Project configuration.

For local (machine-specific) settings, copy this file to `config_local.py` and edit that instead.
"""

from __future__ import annotations

import os


def resolve_data_profile(profile: str) -> dict[str, str]:
    profile = (profile or "").strip().lower()
    profiles = {
        # Repo demo data so the dashboard runs out-of-the-box.
        "sample": {
            "TRANSACTIONS_FILE_PATH": "sample_data/transactions_sample.csv",
            "STOCK_INFO_FILE_PATH": "sample_data/ticker_mapping.csv",
            "DATA_FOLDER": "sample_data/price_data",
        },
        # Default "personal" locations used by this repo's setup (.gitignored).
        "personal": {
            "TRANSACTIONS_FILE_PATH": "Account.csv",
            "STOCK_INFO_FILE_PATH": "Stock_info.csv",
            "DATA_FOLDER": "my_stock_data",
        },
    }
    if profile not in profiles:
        valid = ", ".join(sorted(profiles.keys()))
        raise ValueError(f"Unknown DATA_PROFILE '{profile}'. Valid: {valid}")
    return profiles[profile]


# Change this ONE line to switch between "sample" and "personal".
# Optional: set env var `DEGIRO_PROFILE` to avoid editing code.
DATA_PROFILE = os.getenv("DEGIRO_PROFILE", "personal")

_paths = resolve_data_profile(DATA_PROFILE)

# DeGiro transactions export CSV
TRANSACTIONS_FILE_PATH = _paths["TRANSACTIONS_FILE_PATH"]

# Mapping file: Product Name -> Ticker (+ optional CashEquivalent flag)
STOCK_INFO_FILE_PATH = _paths["STOCK_INFO_FILE_PATH"]

# Local folder containing per-ticker price CSVs
DATA_FOLDER = _paths["DATA_FOLDER"]

# Available benchmark tickers and a default
BENCHMARK_OPTIONS = ["VUSA.DE", "EQQQ.DE", "VWC.DE", "ASML.AS", "ABEC.DE", "NVD.DE", "VVSM.DE"]
DEFAULT_BENCHMARK = "VUSA.DE"

# Optional: stitch partial-history tickers using a proxy ticker for older history.
# For example, yfinance may have limited history for some UCITS variants; this keeps recent prices accurate
# while backfilling older dates from a close proxy (scaled to match at the first overlap date).
TICKER_PRICE_STITCHES = {
    "VUAA.DE": "VUSA.DE",
}

# Dash server port
DASH_PORT = 5052
