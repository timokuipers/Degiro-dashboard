import time
from typing import Optional

import pandas as pd

try:
    import yfinance as yf
except ImportError:
    print("ERROR: yfinance is not installed. Install with:")
    print("       python -m pip install yfinance")
    raise SystemExit(1)

try:
    from config_local import STOCK_INFO_FILE_PATH
except ImportError:
    from config import STOCK_INFO_FILE_PATH

from fundamentals import build_fundamentals_payload, write_cached_fundamentals


PAUSE_BETWEEN_REQUESTS_SEC = 2


def _normalize_label(label: str) -> str:
    return "".join(ch for ch in str(label).lower() if ch.isalnum())


def _find_row_label(df: pd.DataFrame, candidates: list) -> Optional[str]:
    if df is None or df.empty:
        return None
    normalized_candidates = {_normalize_label(c) for c in candidates}
    for label in df.index:
        if _normalize_label(label) in normalized_candidates:
            return label
    return None


def _quarterly_from_income_stmt(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    if df is None or df.empty:
        return None

    revenue_labels = ["Total Revenue", "TotalRevenue", "Revenue"]
    earnings_labels = [
        "Net Income",
        "NetIncome",
        "Net Income Common Stockholders",
        "Net Income Applicable To Common Shares",
    ]

    revenue_label = _find_row_label(df, revenue_labels)
    earnings_label = _find_row_label(df, earnings_labels)

    if revenue_label is None and earnings_label is None:
        # Fallback: best-effort substring match
        for label in df.index:
            norm = _normalize_label(label)
            if "totalrevenue" in norm or (norm.endswith("revenue") and "operating" not in norm):
                revenue_label = revenue_label or label
            if "netincome" in norm:
                earnings_label = earnings_label or label

    if revenue_label is None and earnings_label is None:
        return None

    series_map = {}
    if revenue_label is not None:
        series_map["Revenue"] = pd.to_numeric(df.loc[revenue_label], errors="coerce")
    if earnings_label is not None:
        series_map["Earnings"] = pd.to_numeric(df.loc[earnings_label], errors="coerce")

    qdf = pd.DataFrame(series_map)
    qdf.index = pd.to_datetime(qdf.index, errors="coerce")
    qdf = qdf.dropna(axis=0, how="all").sort_index()
    if qdf.empty:
        return None
    return qdf


def _get_quarterly_earnings(ticker_obj: yf.Ticker) -> Optional[pd.DataFrame]:
    # Prefer income statement based data; yfinance's `quarterly_earnings` is deprecated.
    for attr in ("quarterly_income_stmt", "quarterly_financials"):
        try:
            df = getattr(ticker_obj, attr)
        except Exception:
            df = None
        qdf = _quarterly_from_income_stmt(df)
        if qdf is not None and not qdf.empty:
            return qdf

    return None


def _get_annual_income(ticker_obj: yf.Ticker) -> Optional[pd.DataFrame]:
    # Newer yfinance versions provide get_income_stmt with a freq option.
    for freq in ("yearly", "annual"):
        try:
            df = ticker_obj.get_income_stmt(freq=freq)
        except Exception:
            df = None
        adf = _quarterly_from_income_stmt(df)
        if adf is not None and not adf.empty:
            return adf

    # Fallback to attribute-based access.
    for attr in ("income_stmt", "financials"):
        try:
            df = getattr(ticker_obj, attr)
        except Exception:
            df = None
        adf = _quarterly_from_income_stmt(df)
        if adf is not None and not adf.empty:
            return adf

    return None


def _get_splits(ticker_obj: yf.Ticker) -> Optional[pd.DataFrame]:
    try:
        splits = ticker_obj.splits
    except Exception:
        splits = None
    if splits is None or getattr(splits, "empty", True):
        return None
    try:
        s = splits.copy()
        s.index = pd.to_datetime(s.index, errors="coerce")
        s = s.dropna()
        if s.empty:
            return None
        return s.to_frame(name="Ratio").sort_index()
    except Exception:
        return None


def main() -> None:
    try:
        stock_info_df = pd.read_csv(STOCK_INFO_FILE_PATH, dtype=str)
    except Exception as e:
        print(f"ERROR: Could not read '{STOCK_INFO_FILE_PATH}'. Error: {e}")
        raise SystemExit(1)

    if "Ticker" not in stock_info_df.columns:
        print(f"ERROR: '{STOCK_INFO_FILE_PATH}' must contain a 'Ticker' column.")
        raise SystemExit(1)

    ticker_list = (
        stock_info_df["Ticker"].fillna("").astype(str).str.strip().replace("", pd.NA).dropna().unique().tolist()
    )

    print(f"Read {len(ticker_list)} tickers from '{STOCK_INFO_FILE_PATH}'.")

    for ticker in ticker_list:
        print("-" * 60)
        print(f"Fetching fundamentals for {ticker} ...")
        try:
            t = yf.Ticker(ticker)
            info = t.info or {}
            quarterly_earnings = _get_quarterly_earnings(t)
            annual_income = _get_annual_income(t)
            splits = _get_splits(t)

            payload = build_fundamentals_payload(
                ticker,
                info=info,
                quarterly_earnings=quarterly_earnings,
                annual_income=annual_income,
                splits=splits,
            )
            path = write_cached_fundamentals(ticker, payload)
            print(f"Saved fundamentals cache: {path}")
        except Exception as e:
            print(f"FAILED for {ticker}: {e}")

        time.sleep(PAUSE_BETWEEN_REQUESTS_SEC)

    print("\nDone.")


if __name__ == "__main__":
    main()
