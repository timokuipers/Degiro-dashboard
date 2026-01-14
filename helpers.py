import sys

import pandas as pd


def _step(msg: str) -> None:
    """Prints a formatted step message to the console."""
    print(f"\n--> {msg}")


def _fatal(msg: str) -> None:
    """Prints a fatal error message and exits the script."""
    print(f"FATAL ERROR: {msg}")
    sys.exit(1)


def pick_price_column(df: pd.DataFrame) -> str:
    """Select a reasonable price column from a DataFrame, preferring adjusted close."""
    preferred = ["Adj Close", "Adj_Close", "Adjusted Close", "Close", "close", "Price", "Last", "PX_LAST", "NAV"]
    for col in preferred:
        if col in df.columns:
            return col
    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    if not numeric_cols:
        raise ValueError("No numeric price columns found in price DataFrame.")
    return numeric_cols[0]
