import os
import re
import time
from datetime import date, timedelta

import pandas as pd

try:
    from config import DATA_FOLDER, STOCK_INFO_FILE_PATH
except ImportError:
    print("ERROR: Could not import configuration from 'config.py'. Please ensure the file exists.")

# --- Configuration ---
DEFAULT_INPUT_CSV = os.getenv("DEGIRO_STOCK_INFO_FILE", STOCK_INFO_FILE_PATH)
DEFAULT_DATA_FOLDER = os.getenv("DEGIRO_DATA_FOLDER", DATA_FOLDER)
DEFAULT_PAUSE_BETWEEN_REQUESTS = 2


def _require_yfinance():
    try:
        import yfinance as yf
    except ImportError:
        print("ERROR: yfinance is not installed. Install with:")
        print("       python -m pip install yfinance")
        raise SystemExit(1)
    return yf


def _normalize_tickers(ticker_list):
    return (
        pd.Series(ticker_list, dtype="string")
        .fillna("")
        .astype(str)
        .str.strip()
        .replace("", pd.NA)
        .dropna()
        .unique()
        .tolist()
    )


def read_tickers_from_csv(input_csv_file: str):
    try:
        stock_info_df = pd.read_csv(input_csv_file, dtype=str)
        ticker_list = stock_info_df["Ticker"].tolist()
        print(f"Successfully read {len(ticker_list)} tickers from '{input_csv_file}'.")
        print("Tickers to process:", ticker_list)
        return _normalize_tickers(ticker_list)
    except Exception as e:
        print(f"ERROR: Could not read '{input_csv_file}'. Please check the file. Error: {e}")
        raise SystemExit(1)


def get_missing_data_tickers(ticker_list, data_folder: str):
    missing = []
    for ticker_symbol in _normalize_tickers(ticker_list):
        safe_filename = f"{ticker_symbol.replace('.', '_')}.csv"
        file_path = os.path.join(data_folder, safe_filename)
        if not os.path.exists(file_path):
            missing.append(ticker_symbol)
    return missing


def download_ticker_data(ticker_list, data_folder: str, pause_between_requests: int = DEFAULT_PAUSE_BETWEEN_REQUESTS):
    yf = _require_yfinance()
    tickers = _normalize_tickers(ticker_list)
    if not tickers:
        print("No tickers to process.")
        return

    if not os.path.exists(data_folder):
        os.makedirs(data_folder)
        print(f"Folder '{data_folder}' was created.")

    for ticker_symbol in tickers:
        print("-" * 50)

        safe_filename = f"{ticker_symbol.replace('.', '_')}.csv"
        file_path = os.path.join(data_folder, safe_filename)

        start_date = None
        file_exists = os.path.exists(file_path)

        if file_exists:
            try:
                # Try to read the file to see if it's valid and find the last date.
                df = pd.read_csv(file_path, index_col="Date", parse_dates=True)
                col_bases = [re.sub(r"\.\d+$", "", str(c)) for c in df.columns]
                if col_bases and all(b == ticker_symbol for b in col_bases):
                    fixed_cols = None
                    if len(df.columns) == 5:
                        fixed_cols = ["Close", "High", "Low", "Open", "Volume"]
                    elif len(df.columns) == 6:
                        fixed_cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
                    if fixed_cols:
                        df.columns = fixed_cols
                        df.index.name = "Date"
                        df.to_csv(file_path)
                        print(f"Detected legacy duplicate-ticker columns in '{safe_filename}'. Rewrote with standard headers.")
                    else:
                        raise ValueError("Detected legacy duplicate-ticker columns")
                if not df.empty and isinstance(df.index, pd.DatetimeIndex):
                    last_date = df.index[-1].date()
                    start_date = last_date + timedelta(days=1)
                    print(f"'{safe_filename}' exists. Last entry: {last_date}. Checking for new data...")
                else:
                    raise ValueError("File is empty or corrupted.")
            except Exception as e:
                print(f"Could not process '{safe_filename}': {e}. Flagging for a full re-download.")
                file_exists = False
        else:
            print(f"File not found for '{ticker_symbol}'. Performing full download...")

        if start_date and start_date > date.today():
            print(f"Data for {ticker_symbol} is already up to date. Skipping.")
            continue

        try:
            # Download the data from yfinance
            if file_exists:
                data = yf.download(ticker_symbol, start=start_date, progress=False)
            else:
                data = yf.download(ticker_symbol, period="max", progress=False)

            # If the downloaded data has a multi-level header, flatten it.
            if isinstance(data.columns, pd.MultiIndex):
                print(f"Detected and cleaning multi-level header for {ticker_symbol}.")
                if data.columns.nlevels >= 2:
                    lvl0 = data.columns.get_level_values(0)
                    lvl1 = data.columns.get_level_values(1)
                    if len(set(lvl1)) == 1 and len(set(lvl0)) > 1:
                        data.columns = lvl0
                    elif len(set(lvl0)) == 1 and len(set(lvl1)) > 1:
                        data.columns = lvl1
                    else:
                        data.columns = data.columns.get_level_values(-1)
                else:
                    data.columns = data.columns.get_level_values(0)

            if not data.empty:
                # Ensure the index is named 'Date' for consistency
                data.index.name = "Date"

                if file_exists:
                    # Append new data without the header
                    data.to_csv(file_path, mode="a", header=False)
                    print(f"Success: Appended {len(data)} new rows for {ticker_symbol}.")
                else:
                    # Save with a clean header, overwriting any bad file
                    data.to_csv(file_path)
                    print(f"Success: Saved full history for {ticker_symbol} to '{safe_filename}'.")
            else:
                if file_exists:
                    print(f"No new data found for {ticker_symbol}.")
                else:
                    print(f"Warning: Could not download any data for {ticker_symbol}. File not created.")

        except Exception as e:
            print(f"FAILED to download data for {ticker_symbol}: {e}")

        time.sleep(pause_between_requests)

    print("\n" + "=" * 50)
    print("Update process is complete.")
    print("All data is now in a clean, standardized format.")
    print(f"Data is saved in the '{data_folder}' folder.")
    print("=" * 50)


def update_from_csv(
    input_csv_file: str = DEFAULT_INPUT_CSV,
    data_folder: str = DEFAULT_DATA_FOLDER,
    pause_between_requests: int = DEFAULT_PAUSE_BETWEEN_REQUESTS,
    *,
    missing_only: bool = False,
):
    ticker_list = read_tickers_from_csv(input_csv_file)
    if missing_only:
        ticker_list = get_missing_data_tickers(ticker_list, data_folder)
        if not ticker_list:
            print("All tickers already have local data. Nothing to download.")
            return
        print(f"Downloading data for {len(ticker_list)} missing tickers.")
    download_ticker_data(ticker_list, data_folder, pause_between_requests=pause_between_requests)


if __name__ == "__main__":
    update_from_csv()
