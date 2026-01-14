import os
import re
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from fundamentals import load_cached_fundamentals
from helpers import _fatal, _step, pick_price_column

try:
    from config_local import TICKER_PRICE_STITCHES
except ImportError:
    try:
        from config import TICKER_PRICE_STITCHES
    except ImportError:
        TICKER_PRICE_STITCHES = {}


def load_and_clean_transactions(path: str) -> pd.DataFrame:
    """Loads and cleans the raw transaction CSV file."""
    _step("Starting Step 2: Load and Clean Transactions")
    if not os.path.exists(path):
        _fatal(f"The transaction file was not found at '{path}'.")
    tx_raw = pd.read_csv(path)

    required_cols = ["Datum", "Tijd", "Omschrijving", "Product", "Unnamed: 8", "Mutatie"]
    missing = [c for c in required_cols if c not in tx_raw.columns]
    if missing:
        _fatal(f"Missing required columns in transaction CSV: {missing}")

    tx_raw["Unnamed: 8"] = pd.to_numeric(
        tx_raw["Unnamed: 8"].astype(str).str.replace(".", "", regex=False).str.replace(",", ".", regex=False),
        errors="coerce",
    )
    tx_raw["datetime"] = pd.to_datetime(tx_raw["Datum"], dayfirst=True, errors="coerce")
    time_series = pd.to_timedelta(tx_raw["Tijd"].astype(str).str.strip() + ":00", errors="coerce")
    tx_raw.loc[time_series.notna(), "datetime"] += time_series[time_series.notna()]
    tx_raw["date"] = tx_raw["datetime"].dt.normalize()
    tx_raw.dropna(subset=["datetime"], inplace=True)

    print(f"    Success: Loaded and cleaned {len(tx_raw)} raw transactions.")
    return tx_raw


def map_products_to_tickers(trades_df: pd.DataFrame, mapping_path: str, *, interactive: bool = False) -> pd.DataFrame:
    """Manages the mapping of product names to stock tickers.

    By default this is non-interactive to avoid blocking the Dash app startup.
    When `interactive=True`, the user is prompted to fill in missing tickers.
    """
    _step("Starting Step 3: Map Product Names to Tickers")
    m_buy = trades_df["Omschrijving"].astype(str).str.contains("Koop", case=False, na=False)
    m_sell = trades_df["Omschrijving"].astype(str).str.contains("Verkoop", case=False, na=False)
    trade_rows = trades_df[m_buy | m_sell].copy()
    unique_products = trade_rows[["Product"]].drop_duplicates().dropna()

    cash_equiv_col = "CashEquivalent"

    if os.path.exists(mapping_path):
        df_stock_info = pd.read_csv(mapping_path, dtype=str)
    else:
        df_stock_info = pd.DataFrame(columns=["Product", "Ticker", cash_equiv_col])

    if "Product" not in df_stock_info.columns:
        df_stock_info["Product"] = ""
    if "Ticker" not in df_stock_info.columns:
        df_stock_info["Ticker"] = ""
    if cash_equiv_col not in df_stock_info.columns:
        df_stock_info[cash_equiv_col] = "0"

    existing_cols = list(df_stock_info.columns)
    ordered_cols = ["Product", "Ticker", cash_equiv_col] + [
        c for c in existing_cols if c not in {"Product", "Ticker", cash_equiv_col}
    ]
    df_stock_info = df_stock_info[ordered_cols].copy()
    df_stock_info["Product"] = df_stock_info["Product"].fillna("").astype(str).str.strip()
    df_stock_info["Ticker"] = df_stock_info["Ticker"].fillna("").astype(str).str.strip()
    df_stock_info[cash_equiv_col] = (
        df_stock_info[cash_equiv_col]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
        .isin({"1", "true", "yes", "y", "on"})
        .map({True: "1", False: "0"})
    )
    df_stock_info = df_stock_info.drop_duplicates(subset=["Product"], keep="last").reset_index(drop=True)

    known_products = set(df_stock_info["Product"].tolist())
    new_product_values = [
        p for p in unique_products["Product"].astype(str).str.strip().tolist() if p and p not in known_products
    ]
    if new_product_values:
        blank_row = {c: "" for c in df_stock_info.columns}
        blank_row[cash_equiv_col] = "0"
        df_stock_info = pd.concat(
            [
                df_stock_info,
                pd.DataFrame(
                    [
                        {**blank_row, "Product": p, "Ticker": ""}
                        for p in new_product_values
                    ]
                ),
            ],
            ignore_index=True,
        )

    missing_ticker_mask = (df_stock_info["Product"] != "") & (df_stock_info["Ticker"] == "")
    missing_count = int(missing_ticker_mask.sum())
    if missing_count:
        print(f"    Found {missing_count} products that need tickers.")
        if interactive:
            for _, row in df_stock_info.loc[missing_ticker_mask].iterrows():
                product_name = str(row["Product"])
                ticker_input = input(f"    Enter Full Ticker for '{product_name}': ").strip().upper()
                df_stock_info.loc[df_stock_info["Product"] == product_name, "Ticker"] = ticker_input
        else:
            if new_product_values:
                print(f"    Added {len(new_product_values)} new products to '{mapping_path}' with empty tickers.")
            print("    Fill in the missing tickers in the CSV and restart the app to include them.")

        df_stock_info.to_csv(mapping_path, index=False, encoding="utf-8")
        print(f"    '{mapping_path}' has been updated.")
    else:
        if new_product_values:
            df_stock_info.to_csv(mapping_path, index=False, encoding="utf-8")
            print(f"    Added {len(new_product_values)} new products to '{mapping_path}'.")
        else:
            print("    Stock information is up-to-date.")

    return df_stock_info


def process_all_transactions(tx: pd.DataFrame, df_stock_info: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Processes all raw transactions to categorize them and calculate cash flow."""
    _step("Starting Step 4: Processing All Transaction Categories")

    description_column, product_column, value_column, currency_column = (
        "Omschrijving",
        "Product",
        "Unnamed: 8",
        "Mutatie",
    )

    # Process Trades
    m_buy = tx[description_column].astype(str).str.contains("Koop", case=False, na=False)
    m_sell = tx[description_column].astype(str).str.contains("Verkoop", case=False, na=False)
    m_fee = tx[description_column].astype(str).str.contains("Transactiekosten", case=False, na=False)
    tx.loc[m_buy, "type"], tx.loc[m_sell, "type"], tx.loc[m_fee, "type"] = "BUY", "SELL", "FEE"

    quantity_regex = r"(?:Koop|Verkoop)\s+([\d.,]+)"
    extracted_quantity_str = tx[description_column].str.extract(quantity_regex, flags=re.IGNORECASE, expand=False)
    tx["Quantity"] = pd.to_numeric(
        extracted_quantity_str.str.replace(".", "", regex=False).str.replace(",", ".", regex=False),
        errors="coerce",
    )

    trades_and_fees = tx[tx["type"].isin(["BUY", "SELL", "FEE"])].copy()
    daily_fees = abs(trades_and_fees[trades_and_fees["type"] == "FEE"].groupby("date")[value_column].sum())
    daily_trade_counts = trades_and_fees[trades_and_fees["type"].isin(["BUY", "SELL"])].groupby("date").size()
    daily_summary = pd.concat([daily_fees.rename("fees"), daily_trade_counts.rename("trades")], axis=1).fillna(0)
    daily_summary["per_trade_cost"] = daily_summary["fees"] / daily_summary["trades"].replace(0, 1)

    trades_df = tx[tx["type"].isin(["BUY", "SELL"])].copy()
    trades_df["Transaction_Costs"] = trades_df["date"].map(daily_summary["per_trade_cost"]).fillna(0)
    trades_df["Gross_Value"] = abs(trades_df[value_column])
    trades_df["Cash_Change"] = np.where(
        trades_df["type"] == "BUY",
        -(trades_df["Gross_Value"] + trades_df["Transaction_Costs"]),
        trades_df["Gross_Value"] - trades_df["Transaction_Costs"],
    )
    trades_df = pd.merge(trades_df, df_stock_info, on="Product", how="left")

    # Cash flow rows for trades
    trades_cashflow = trades_df[["datetime", "type", "Cash_Change"]].rename(
        columns={"datetime": "DateTime", "type": "Type"}
    )
    trades_cashflow["Description"] = "Trade: " + trades_df["Product"].fillna("")

    # Process Dividends/Withholding taxes/Conversions/Interest
    m_div = tx[description_column].astype(str).str.contains(r"\bdividend\b", case=False, na=False)
    m_tax = tx[description_column].astype(str).str.contains(r"dividendbelasting|\btax\b|belasting", case=False, na=False)
    m_valuta = tx[description_column].astype(str).str.contains("Valuta Creditering", case=False, na=False)
    m_interest = tx[description_column].astype(str).str.contains(r"interest|rente", case=False, na=False)
    tx.loc[m_div, "type"] = "DIVIDEND_EVENT"
    tx.loc[m_tax, "type"] = "TAX_EVENT"
    tx.loc[m_valuta, "type"] = "CONVERSION_EVENT"
    tx.loc[m_interest, "type"] = "INTEREST_EVENT"

    dividends = tx[tx["type"] == "DIVIDEND_EVENT"].copy()
    taxes = tx[tx["type"] == "TAX_EVENT"].copy()
    conversions = tx[tx["type"] == "CONVERSION_EVENT"].copy()
    interests = tx[tx["type"] == "INTEREST_EVENT"].copy()
    taxes["_matched"] = False
    conversions["_matched"] = False

    dividend_records = []
    tax_records = []
    for _, div_row in dividends.iterrows():
        div_date = div_row["datetime"]
        div_product = div_row[product_column]
        div_currency = str(div_row[currency_column]).upper().strip()
        div_amount = float(div_row[value_column]) if pd.notna(div_row[value_column]) else 0.0

        # Try to match withholding tax lines close to the dividend event.
        search_start = div_date - pd.Timedelta(days=1)
        search_end = div_date + pd.Timedelta(days=5)
        tax_amount = 0.0
        potential_taxes = taxes[
            (~taxes["_matched"])
            & (taxes[product_column] == div_product)
            & (taxes["datetime"].between(search_start, search_end))
        ]
        if not potential_taxes.empty:
            matched_tax = potential_taxes.sort_values("datetime").iloc[0]
            tax_amount = float(matched_tax[value_column]) if pd.notna(matched_tax[value_column]) else 0.0
            taxes.loc[matched_tax.name, "_matched"] = True

        net_orig_ccy = div_amount + tax_amount

        fx_rate = None
        net_eur_amount = None
        if div_currency == "EUR":
            fx_rate = 1.0
            net_eur_amount = net_orig_ccy
        else:
            net_abs = abs(net_orig_ccy)
            if net_abs > 0:
                lower, upper = net_abs * 0.65, net_abs * 1.35
                potential_conversions = conversions[
                    (~conversions["_matched"])
                    & (conversions["datetime"].between(div_date, search_end))
                    & (abs(conversions[value_column]).between(lower, upper))
                ]
                if not potential_conversions.empty:
                    matched_conv = potential_conversions.sort_values("datetime").iloc[0]
                    conv_eur_amount = (
                        float(matched_conv[value_column]) if pd.notna(matched_conv[value_column]) else 0.0
                    )
                    conversions.loc[matched_conv.name, "_matched"] = True
                    net_eur_amount = conv_eur_amount
                    if net_orig_ccy != 0:
                        fx_rate = net_eur_amount / net_orig_ccy

        if fx_rate is None or net_eur_amount is None or abs(net_eur_amount) < 1e-12:
            # If we cannot convert to EUR reliably, skip (the dashboard is EUR-based).
            continue

        gross_eur = div_amount * fx_rate
        tax_eur = tax_amount * fx_rate

        dividend_records.append(
            {
                "DateTime": div_date,
                "Type": "DIVIDEND",
                "Description": f"Dividend {div_product}",
                "Cash_Change": gross_eur,
                "Product": div_product,
            }
        )
        if abs(tax_eur) > 1e-12:
            tax_records.append(
                {
                    "DateTime": div_date,
                    "Type": "WITHHOLDING_TAX",
                    "Description": f"Withholding tax {div_product}",
                    "Cash_Change": tax_eur,
                    "Product": div_product,
                }
            )

    dividends_cashflow = pd.DataFrame(dividend_records)
    withholding_tax_cashflow = pd.DataFrame(tax_records)
    if not dividends_cashflow.empty:
        dividends_cashflow = pd.merge(dividends_cashflow, df_stock_info, on="Product", how="left")
    if not withholding_tax_cashflow.empty:
        withholding_tax_cashflow = pd.merge(withholding_tax_cashflow, df_stock_info, on="Product", how="left")

    interest_cashflow = pd.DataFrame()
    if not interests.empty:
        interest_cashflow = pd.DataFrame(
            {
                "DateTime": interests["datetime"],
                "Type": "INTEREST",
                "Description": interests[description_column],
                "Cash_Change": interests[value_column],
            }
        )

    # Process Costs
    cost_keywords = "Aansluitingskosten|Servicekosten|Bewaarloon|Inactiviteitskosten|fee|kosten"
    m_all_costs = tx[description_column].astype(str).str.contains(cost_keywords, case=False, na=False)
    m_trade_costs = tx[description_column].astype(str).str.contains("Transactiekosten", case=False, na=False)
    misc_costs_df = tx[m_all_costs & ~m_trade_costs].copy()
    costs_cashflow = pd.DataFrame(
        {
            "DateTime": misc_costs_df["datetime"],
            "Type": "COST",
            "Description": misc_costs_df[description_column],
            "Cash_Change": -abs(misc_costs_df[value_column]),
        }
    )

    # Process Funding (external flows)
    m_ideal_deposit = tx[description_column].astype(str).str.contains("iDEAL Deposit", case=False, na=False)
    m_ideal_reservation = tx[description_column].astype(str).str.contains("Reservation iDEAL", case=False, na=False)
    deposits_final = pd.DataFrame(
        {
            "DateTime": tx.loc[m_ideal_deposit, "datetime"],
            "Type": "DEPOSIT",
            "Description": tx.loc[m_ideal_deposit, description_column],
            "Cash_Change": abs(tx.loc[m_ideal_deposit, value_column]),
        }
    )
    reservations_final = pd.DataFrame(
        {
            "DateTime": tx.loc[m_ideal_reservation, "datetime"],
            "Type": "DEPOSIT",
            "Description": tx.loc[m_ideal_reservation, description_column],
            "Cash_Change": tx.loc[m_ideal_reservation, value_column],
        }
    )
    m_withdrawal = tx[description_column].astype(str).str.contains("Opname|Withdrawal", case=False, na=False)
    withdrawals_raw = tx[m_withdrawal].copy()
    if not withdrawals_raw.empty:
        withdrawals_raw["abs_amount"] = withdrawals_raw[value_column].abs().round(2)
        sorted_w = withdrawals_raw.sort_values(by=["abs_amount", "datetime"])
        sorted_w["group_id"] = (
            (sorted_w["abs_amount"] != sorted_w["abs_amount"].shift(1))
            | (sorted_w["datetime"].diff() > pd.Timedelta(days=4))
        ).cumsum()
        deduplicated_w = sorted_w.groupby("group_id").last(numeric_only=False)
        withdrawals_final = pd.DataFrame(
            {
                "DateTime": deduplicated_w["datetime"],
                "Type": "WITHDRAWAL",
                "Description": deduplicated_w[description_column],
                "Cash_Change": -abs(deduplicated_w[value_column]),
            }
        )
    else:
        withdrawals_final = pd.DataFrame(columns=["DateTime", "Type", "Description", "Cash_Change"])

    # Assemble final DataFrames
    funding_cashflow = pd.concat([deposits_final, reservations_final, withdrawals_final], ignore_index=True)
    all_cash_events = pd.concat(
        [
            trades_cashflow,
            dividends_cashflow,
            withholding_tax_cashflow,
            interest_cashflow,
            costs_cashflow,
            funding_cashflow,
        ],
        ignore_index=True,
    ).dropna(subset=["Cash_Change"])
    all_cash_events = all_cash_events[all_cash_events["Cash_Change"] != 0].sort_values("DateTime").reset_index(
        drop=True
    )

    print(
        "    Success: Processed "
        f"{len(trades_df)} trades, {len(dividends_cashflow)} dividends, "
        f"{len(costs_cashflow)} costs, and {len(funding_cashflow)} funding movements."
    )
    if "Ticker" in trades_df.columns:
        trades_df["Ticker"] = trades_df["Ticker"].astype("string").str.strip()
        trades_df.loc[trades_df["Ticker"] == "", "Ticker"] = pd.NA
    return trades_df.dropna(subset=["Ticker"]), funding_cashflow, all_cash_events


def load_stock_data(folder: str) -> Dict[str, pd.DataFrame]:
    """Loads all local stock data CSV files from a specified folder."""
    _step(f"Starting Step 5: Load All Local Stock Data from '{folder}'")
    if not os.path.isdir(folder):
        _fatal(f"Data folder '{folder}' does not exist.")
    stock_dataframes: Dict[str, pd.DataFrame] = {}
    for file_name in [f for f in os.listdir(folder) if f.lower().endswith(".csv")]:
        ticker = os.path.splitext(file_name)[0].replace("_", ".")
        fpath = os.path.join(folder, file_name)
        try:
            df = pd.read_csv(fpath, index_col=0, parse_dates=True)
            df = df[~df.index.duplicated(keep="last")].sort_index()
            df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
            df.columns = [str(c) for c in df.columns]
            col_bases = [re.sub(r"\.\d+$", "", c) for c in df.columns]
            if col_bases and all(b == ticker for b in col_bases):
                if len(df.columns) == 5:
                    df.columns = ["Close", "High", "Low", "Open", "Volume"]
                elif len(df.columns) == 6:
                    df.columns = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
            stock_dataframes[ticker] = df
        except Exception as e:
            print(f"    Warning: Could not read '{file_name}': {e}")

    for target_ticker, proxy_ticker in (TICKER_PRICE_STITCHES or {}).items():
        target = str(target_ticker).strip()
        proxy = str(proxy_ticker).strip()
        if not target or not proxy or target not in stock_dataframes or proxy not in stock_dataframes:
            continue

        target_df = stock_dataframes.get(target)
        proxy_df = stock_dataframes.get(proxy)
        if target_df is None or target_df.empty or proxy_df is None or proxy_df.empty:
            continue

        try:
            target_col = pick_price_column(target_df)
            proxy_col = pick_price_column(proxy_df)
        except Exception:
            continue

        target_series = pd.to_numeric(target_df[target_col], errors="coerce").dropna()
        proxy_series = pd.to_numeric(proxy_df[proxy_col], errors="coerce").dropna()
        if target_series.empty or proxy_series.empty:
            continue

        first_target_date = target_series.index.min()
        if pd.isna(first_target_date) or proxy_series.index.min() >= first_target_date:
            continue

        proxy_at_start = proxy_series.reindex([first_target_date], method="ffill").iloc[0]
        target_at_start = target_series.loc[first_target_date]
        if pd.isna(proxy_at_start) or pd.isna(target_at_start) or float(proxy_at_start) <= 0:
            continue

        scale = float(target_at_start) / float(proxy_at_start)
        if not np.isfinite(scale) or scale <= 0:
            continue

        early_proxy = proxy_df.loc[proxy_df.index < first_target_date].copy()
        if not early_proxy.empty:
            for col in early_proxy.columns:
                if col not in target_df.columns:
                    continue
                if str(col).strip().lower() == "volume":
                    continue
                early_proxy[col] = pd.to_numeric(early_proxy[col], errors="coerce") * scale

        combined_df = pd.concat([early_proxy, target_df])
        combined_df = combined_df[~combined_df.index.duplicated(keep="last")].sort_index()
        col_order = list(target_df.columns) + [c for c in combined_df.columns if c not in target_df.columns]
        stock_dataframes[target] = combined_df[col_order]
        print(
            f"    Stitched '{target}' history using '{proxy}' (scale={scale:.6f}) "
            f"before {first_target_date.date()}."
        )
    print(f"    Success: Loaded price data for {len(stock_dataframes)} tickers.")
    return stock_dataframes


def apply_split_adjustments(trades_df: pd.DataFrame) -> pd.DataFrame:
    """Adjust trade quantities for stock splits, so quantities match split-adjusted prices.

    Uses cached fundamentals (update via `python update_fundamentals.py`) to find split history.
    If no split data is available, this is a no-op.
    """
    if trades_df is None or trades_df.empty:
        return trades_df
    if "Ticker" not in trades_df.columns or "Quantity" not in trades_df.columns:
        return trades_df

    out = trades_df.copy()
    if "date" in out.columns:
        trade_dates = pd.to_datetime(out["date"], errors="coerce").dt.normalize()
    else:
        trade_dates = pd.to_datetime(out.get("datetime"), errors="coerce").dt.normalize()

    out["Split_Factor"] = 1.0

    tickers = out["Ticker"].dropna().astype(str).str.strip().replace("", pd.NA).dropna().unique().tolist()
    if not tickers:
        return out

    _step("Applying split adjustments (if any)")

    for ticker in tickers:
        fundamentals = load_cached_fundamentals(ticker) or {}
        split_records = fundamentals.get("splits") or []
        if not split_records:
            continue

        sdf = pd.DataFrame(split_records)
        if sdf.empty or "Date" not in sdf.columns or "Ratio" not in sdf.columns:
            continue

        sdf["Date"] = pd.to_datetime(sdf["Date"], errors="coerce").dt.normalize()
        sdf["Ratio"] = pd.to_numeric(sdf["Ratio"], errors="coerce")
        sdf = sdf.dropna(subset=["Date", "Ratio"])
        sdf = sdf[sdf["Ratio"] > 0]
        if sdf.empty:
            continue

        sdf = sdf.sort_values("Date")
        split_dates = sdf["Date"].values.astype("datetime64[ns]")
        ratios = sdf["Ratio"].to_numpy(dtype=float)
        # For each split date i: product of ratios[i:] (used for trades before that split).
        cumprod_from_i = np.cumprod(ratios[::-1])[::-1]

        mask = out["Ticker"].astype(str).str.strip() == str(ticker)
        dates = trade_dates.where(mask).dropna().values.astype("datetime64[ns]")
        if dates.size == 0:
            continue

        idx = np.searchsorted(split_dates, dates, side="right")
        factors = np.ones_like(idx, dtype=float)
        valid = idx < len(cumprod_from_i)
        if np.any(valid):
            factors[valid] = cumprod_from_i[idx[valid]]

        mask_idx = out.index[mask & trade_dates.notna()]
        if len(mask_idx) != len(factors):
            # Fallback: align via series mapping if lengths mismatch for any reason.
            factor_series = pd.Series(1.0, index=out.index[mask])
            d = trade_dates.loc[mask].dropna()
            idx2 = np.searchsorted(split_dates, d.values.astype("datetime64[ns]"), side="right")
            factors2 = np.ones_like(idx2, dtype=float)
            valid2 = idx2 < len(cumprod_from_i)
            if np.any(valid2):
                factors2[valid2] = cumprod_from_i[idx2[valid2]]
            factor_series.loc[d.index] = factors2
            out.loc[mask, "Split_Factor"] = factor_series.values
            out.loc[mask, "Quantity"] = out.loc[mask, "Quantity"] * factor_series.values
        else:
            out.loc[mask_idx, "Split_Factor"] = factors
            out.loc[mask_idx, "Quantity"] = out.loc[mask_idx, "Quantity"] * factors

    return out


def reconstruct_holdings(trades_df: pd.DataFrame, funding_cashflow: pd.DataFrame) -> Tuple[pd.DatetimeIndex, pd.DataFrame]:
    """Reconstructs daily stock holdings based on the trade history."""
    _step("Starting Step 6: Reconstruct Daily Holdings")
    trades_df["quantity_change"] = np.where(trades_df["type"] == "BUY", trades_df["Quantity"], -trades_df["Quantity"])
    daily_changes = trades_df.pivot_table(
        index="date", columns="Ticker", values="quantity_change", aggfunc="sum"
    ).fillna(0)
    start_date = min(trades_df["date"].min(), funding_cashflow["DateTime"].min())
    end_date = pd.Timestamp.today().normalize()
    full_date_range = pd.date_range(start=start_date, end=end_date, freq="D")
    holdings_over_time = daily_changes.reindex(full_date_range, fill_value=0).cumsum()
    print("    Success: Reconstructed holdings for each day.")
    return full_date_range, holdings_over_time


def compute_portfolio_and_benchmark_values(
    full_date_range,
    holdings_over_time,
    stock_dataframes,
    benchmark_ticker,
    funding_cashflow,
    all_cash_events,
    *,
    cash_equivalent_tickers: list[str] | None = None,
    trades_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Computes daily portfolio values and simulates a benchmark buy-and-hold strategy."""
    _step(f"Starting Step 7: Re-calculating for Benchmark '{benchmark_ticker}'")
    prices_over_time = pd.DataFrame(index=full_date_range)
    for ticker in holdings_over_time.columns:
        if ticker in stock_dataframes:
            df, price_col = stock_dataframes[ticker], pick_price_column(stock_dataframes[ticker])
            prices_over_time[ticker] = df[price_col].reindex(full_date_range).ffill()
    stock_value = (holdings_over_time * prices_over_time).sum(axis=1).rename("Stock_Value")

    daily_net_cash_change = all_cash_events.groupby(pd.to_datetime(all_cash_events["DateTime"]).dt.normalize())[
        "Cash_Change"
    ].sum()
    cash_balance = daily_net_cash_change.reindex(full_date_range, fill_value=0).cumsum().rename("Cash_Balance")

    actual_portfolio_value = (stock_value + cash_balance).rename("Actual_Portfolio_Value")

    daily_funding = funding_cashflow.groupby(pd.to_datetime(funding_cashflow["DateTime"]).dt.normalize())[
        "Cash_Change"
    ].sum()
    net_cash_invested = daily_funding.reindex(full_date_range, fill_value=0).cumsum().rename("Net_Cash_Invested")

    if benchmark_ticker not in stock_dataframes:
        _fatal(f"Benchmark ticker '{benchmark_ticker}' not found.")
    bmk_df, bmk_price_col = stock_dataframes[benchmark_ticker], pick_price_column(stock_dataframes[benchmark_ticker])
    benchmark_prices = bmk_df[[bmk_price_col]].rename(columns={bmk_price_col: "Price"}).reindex(full_date_range).ffill().dropna()

    cash_equivalent_flow = pd.Series(0.0, index=benchmark_prices.index)
    cash_equivalent_balance = pd.Series(0.0, index=benchmark_prices.index, name="Cash_Equivalent_Balance")
    if cash_equivalent_tickers and trades_df is not None and not trades_df.empty:
        cash_equivalent_set = set(
            pd.Series(cash_equivalent_tickers, dtype="string").dropna().astype(str).str.strip()
        )
        if cash_equivalent_set and "Ticker" in trades_df.columns and "Cash_Change" in trades_df.columns:
            trade_dates = pd.to_datetime(trades_df["date"], errors="coerce").dt.normalize()
            tickers = trades_df["Ticker"].astype("string").fillna("").astype(str).str.strip()
            cash_changes = pd.to_numeric(trades_df["Cash_Change"], errors="coerce").fillna(0.0)
            mask = tickers.isin(cash_equivalent_set)
            ce_daily = cash_changes[mask].groupby(trade_dates[mask]).sum()
            cash_equivalent_flow = ce_daily.reindex(benchmark_prices.index, fill_value=0.0)
            cash_equivalent_balance = (-cash_equivalent_flow).cumsum().clip(lower=0.0).rename("Cash_Equivalent_Balance")

    aligned_funding = daily_funding.reindex(benchmark_prices.index, fill_value=0) + cash_equivalent_flow
    buy_and_hold_shares = 0.0
    bh_values = []
    for dt, price in benchmark_prices["Price"].items():
        cash = aligned_funding.loc[dt]
        if price > 0:
            if cash > 0:
                buy_and_hold_shares += cash / price
            elif cash < 0:
                buy_and_hold_shares = max(0, buy_and_hold_shares - abs(cash) / price)
        bh_values.append((buy_and_hold_shares * price) + float(cash_equivalent_balance.loc[dt]))
    bh_series = pd.Series(bh_values, index=benchmark_prices.index, name="BH_Portfolio_Value")

    final_df = pd.concat(
        [net_cash_invested, bh_series, actual_portfolio_value, stock_value, cash_balance, cash_equivalent_balance],
        axis=1,
    )
    print("    Success: Final performance DataFrame is ready.")
    return final_df.ffill().fillna(0)
