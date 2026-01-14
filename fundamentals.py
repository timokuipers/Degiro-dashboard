import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, Optional

import pandas as pd

try:
    from config_local import DATA_FOLDER
except ImportError:
    from config import DATA_FOLDER


FUNDAMENTALS_FOLDER = os.path.join(DATA_FOLDER, "fundamentals")


def _safe_filename(value: str) -> str:
    return "".join(ch if (ch.isalnum() or ch in ("_", "-", ".")) else "_" for ch in value)


def fundamentals_cache_path(ticker: str) -> str:
    safe = _safe_filename(ticker.replace(".", "_"))
    return os.path.join(FUNDAMENTALS_FOLDER, f"{safe}.json")


def load_cached_fundamentals(ticker: str) -> Optional[Dict[str, Any]]:
    path = fundamentals_cache_path(ticker)
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def write_cached_fundamentals(ticker: str, payload: Dict[str, Any]) -> str:
    os.makedirs(FUNDAMENTALS_FOLDER, exist_ok=True)
    path = fundamentals_cache_path(ticker)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return path


def _jsonable(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    try:
        if pd.isna(value):
            return None
    except Exception:
        pass
    try:
        return float(value)
    except Exception:
        return str(value)


def _extract_info_subset(info: Dict[str, Any]) -> Dict[str, Any]:
    keys = [
        "shortName",
        "longName",
        "symbol",
        "quoteType",
        "currency",
        "financialCurrency",
        "exchange",
        "sector",
        "industry",
        "marketCap",
        "sharesOutstanding",
        "beta",
        "trailingPE",
        "forwardPE",
        "pegRatio",
        "priceToBook",
        "dividendYield",
        "payoutRatio",
        "profitMargins",
        "grossMargins",
        "operatingMargins",
        "returnOnEquity",
        "debtToEquity",
        "totalDebt",
        "totalCash",
        "freeCashflow",
        "revenueGrowth",
        "earningsGrowth",
    ]
    out: Dict[str, Any] = {}
    for k in keys:
        if k in info:
            out[k] = _jsonable(info.get(k))
    return out


def _serialize_quarterly_earnings(df: pd.DataFrame) -> list:
    if df is None or df.empty:
        return []
    q = df.copy()
    q = q.reset_index()
    date_col = q.columns[0]
    q = q.rename(columns={date_col: "Date"})
    q["Date"] = pd.to_datetime(q["Date"], errors="coerce").dt.date.astype("string")
    records = []
    for _, row in q.iterrows():
        records.append(
            {
                "Date": row.get("Date"),
                "Revenue": _jsonable(row.get("Revenue")),
                "Earnings": _jsonable(row.get("Earnings")),
            }
        )
    return records


def _serialize_splits(df: Optional[pd.DataFrame]) -> list:
    if df is None or df.empty:
        return []
    s = df.copy()
    s = s.reset_index()
    date_col = s.columns[0]
    s = s.rename(columns={date_col: "Date"})
    s["Date"] = pd.to_datetime(s["Date"], errors="coerce").dt.date.astype("string")
    ratio_col = None
    for candidate in ("Ratio", "Stock Splits", "Split"):
        if candidate in s.columns:
            ratio_col = candidate
            break
    if ratio_col is None:
        # Best-effort: first non-date column
        non_date_cols = [c for c in s.columns if c != "Date"]
        ratio_col = non_date_cols[0] if non_date_cols else None
    if ratio_col is None:
        return []
    records = []
    for _, row in s.iterrows():
        records.append({"Date": row.get("Date"), "Ratio": _jsonable(row.get(ratio_col))})
    return records


def build_fundamentals_payload(
    ticker: str,
    *,
    info: Dict[str, Any],
    quarterly_earnings: Optional[pd.DataFrame],
    annual_income: Optional[pd.DataFrame] = None,
    splits: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    return {
        "ticker": ticker,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "info": _extract_info_subset(info or {}),
        "quarterly_earnings": _serialize_quarterly_earnings(quarterly_earnings),
        "annual_income": _serialize_quarterly_earnings(annual_income),
        "splits": _serialize_splits(splits),
    }
