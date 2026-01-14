# DeGiro Tool

Dash dashboard to analyze a DeGiro transactions export using locally stored price CSVs.

How it works: `HOW_IT_WORKS.md`

## Screenshots

Add screenshots to `docs/screenshots/` (PNG recommended) with these filenames:
- `01-holdings.png`
- `02-performance.png`
- `03-attribution.png`
- `04-stock-details.png`
- `05-cashflow.png`

They will render here once added:

![Holdings](docs/screenshots/01-holdings.png)
![Performance](docs/screenshots/02-performance.png)
![Attribution](docs/screenshots/03-attribution.png)
![Stock Details](docs/screenshots/04-stock-details.png)
![Cash Flow](docs/screenshots/05-cashflow.png)

## Setup

1. Create and activate a virtual environment (recommended).
2. Install dependencies:
   - `python -m pip install -r requirements.txt`
   - Optional features (IRR/Beta + price downloader): `python -m pip install -r requirements-optional.txt`

## Data files

- Sample data (default):
  - Transactions: `sample_data/transactions_sample.csv`
  - Ticker mapping: `sample_data/ticker_mapping.csv`
  - Price data: `sample_data/price_data/`
  - The sample transactions are synthetic demo data (not personal data).
- Your own data:
  - Quick toggle (1 line): set `DATA_PROFILE = "personal"` in `config.py`.
  - Copy `config_local.example.py` to `config_local.py` and set `TRANSACTIONS_FILE_PATH`, `STOCK_INFO_FILE_PATH`, and `DATA_FOLDER`.
  - Alternatively, set env vars `DEGIRO_TRANSACTIONS_FILE`, `DEGIRO_STOCK_INFO_FILE`, and `DEGIRO_DATA_FOLDER`.
- Price downloader (optional):
  - Run `python update_stock_data.py` to download/update price CSVs via `yfinance`.
- Fundamentals cache (optional):
  - Use `python update_fundamentals.py` to cache quarterly revenue/earnings and key ratios via `yfinance`.
  - The dashboard reads cached fundamentals from `my_stock_data/fundamentals/`.
- Ticker mapping:
  - The mapping CSV maps `Product` to `Ticker` and may include `CashEquivalent` (`1`/`0`) to treat holdings as cash (0% benchmark return).
  - On startup, unknown products are appended with an empty `Ticker`. Fill them in and restart.

Note: Your personal `Account*.csv`, `Stock_info*.csv`, and `my_stock_data/` are ignored by git (see `.gitignore`).

## Running

- Preferred entrypoint: `python app.py`
- Also works: `python main.py` or `python Main`

The server prints a URL like `http://127.0.0.1:<port>/`.

Tip: the port is configurable via `DASH_PORT` in `config_local.py` or `DEGIRO_DASH_PORT`.

## Local configuration (recommended)

Copy `config_local.example.py` to `config_local.py` and edit your local paths/port there. `config_local.py` is ignored by git.
