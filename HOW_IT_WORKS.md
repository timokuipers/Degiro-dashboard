# How This Project Works

This document explains the full data flow and the key calculations used in the DeGiro dashboard, from raw CSVs -> processed tables/plots.

The implementation lives mainly in:
- `app.py` (Dash app, callbacks, wires everything together)
- `pipeline.py` (data loading + portfolio/benchmark reconstruction)
- `visuals.py` (plots + tables)
- `analytics.py` (IRR, beta, Sharpe, CAGR helpers)
- `update_stock_data.py` and `update_fundamentals.py` (optional data downloaders)
- `config.py` / `config_local.py` (paths and settings)

## 1) Inputs (files and expected formats)

### 1.1 Transactions CSV (`TRANSACTIONS_FILE_PATH`)
Default: `sample_data/transactions_sample.csv`

The pipeline expects a DeGiro-export-like CSV with these columns:
- `Datum` (day-first date like `02-01-2025`)
- `Tijd` (time like `10:15`)
- `Omschrijving` (description; used for categorization)
- `Product` (instrument name; used for mapping to tickers)
- `Unnamed: 8` (numeric amount, read as EU-format number)
- `Mutatie` (currency code like `EUR`)

Key parsing rules in `pipeline.py`:
- `Unnamed: 8` is parsed as a number by removing thousands separators `.` and converting decimal comma `,` -> `.`.
- `datetime` = `Datum` + `Tijd`; `date` is the normalized date (midnight).
- Rows are categorized by matching substrings in `Omschrijving`:
  - Trades: contains `Koop` (BUY) or `Verkoop` (SELL)
  - Trade fees: contains `Transactiekosten` (FEE)
  - Dividend: contains `dividend`
  - Withholding tax: contains `dividendbelasting` / `belasting` / `tax`
  - Interest: contains `interest` or `rente`
  - Funding: contains `iDEAL Deposit`, `Reservation iDEAL`, `Opname` or `Withdrawal`
  - Other costs: matches `Servicekosten`, `Bewaarloon`, etc.

Important: the dashboard is EUR-based. Dividend and tax rows in other currencies are only included if they can be matched to a conversion row (`Valuta Creditering`) so the net amount can be expressed in EUR.

### 1.2 Ticker mapping CSV (`STOCK_INFO_FILE_PATH`)
Default: `sample_data/ticker_mapping.csv`

Columns:
- `Product` (matches the transactions' `Product`)
- `Ticker` (e.g. `VWCE.DE`, `ASML.AS`)
- `CashEquivalent` (`1`/`0`)

How it's used:
- Trades/dividends/taxes get a `Ticker` by merging on `Product`.
- `CashEquivalent=1` marks an instrument as "cash-like" for benchmark comparisons (see section 3.4).

Auto-updating:
- On startup the app runs `map_products_to_tickers(...)` which appends unknown products to the mapping CSV with an empty ticker (so you can fill them in).
- This is non-interactive by default to avoid blocking the Dash server; set `DEGIRO_PROMPT_TICKERS=1` to allow prompting in a terminal.

### 1.3 Price CSV folder (`DATA_FOLDER`)
Default: `sample_data/price_data/`

Each ticker has a CSV named like:
- `VWCE_DE.csv` for `VWCE.DE` (dots replaced with `_`)

Format:
- Index column is a date (`Date`) and is parsed as the DataFrame index.
- Common columns: `Close`, `High`, `Low`, `Open`, `Volume`.

The code chooses a "price" column using `helpers.pick_price_column()`:
- Prefers `Adj Close`/`Adjusted Close` if present, else `Close`, else first numeric column.

Legacy header cleanup:
- The loader in `pipeline.load_stock_data()` detects legacy CSVs where the columns were accidentally written as `TICKER`, `TICKER.1`, ... and renames them back to standard OHLCV.

## 2) Startup data flow (what happens when you run `python app.py`)

`app.main()` runs a heavy one-time pipeline via `run_once_data_pipeline()`:

1. **Load & clean transactions** (`pipeline.load_and_clean_transactions`)
   - Reads the CSV, parses dates/times, and creates `datetime` and `date`.

2. **Map products -> tickers** (`pipeline.map_products_to_tickers`)
   - Ensures `STOCK_INFO_FILE_PATH` exists and contains `Product`, `Ticker`, `CashEquivalent`.
   - Adds missing products with blank tickers.

3. **Process transactions** (`pipeline.process_all_transactions`)
   - Produces:
     - `trades_df`: BUY/SELL trades with derived fields (`Gross_Value`, `Transaction_Costs`, `Cash_Change`, `Ticker`).
     - `funding_cashflow`: deposits/withdrawals used for IRR and benchmark simulation.
     - `all_cash_events`: all cash-affecting events used for cash balance and cash flow plot.

4. **Split adjustments (optional)** (`pipeline.apply_split_adjustments`)
   - Uses cached fundamentals (`my_stock_data/fundamentals/*.json`) to detect stock splits and adjusts trade quantities.
   - If no split info is cached, this is effectively a no-op.

5. **Load local prices** (`pipeline.load_stock_data`)
   - Reads all ticker CSVs from `DATA_FOLDER`.
   - Applies optional price stitching (section 3.2).

6. **Reconstruct daily holdings** (`pipeline.reconstruct_holdings`)
   - Converts trade events into a daily quantity table per ticker.
   - Uses a daily date range from the first trade/funding date to "today".

7. **Compute performance series vs benchmark** (`pipeline.compute_portfolio_and_benchmark_values`)
   - Produces a daily DataFrame with:
     - `Net_Cash_Invested` (deposits minus withdrawals, cumulative)
     - `BH_Portfolio_Value` (simulated benchmark "buy and hold" value)
     - `Actual_Portfolio_Value` (stock value + cash balance)
     - `Stock_Value`, `Cash_Balance`, and `Cash_Equivalent_Balance`

After that, `visuals.py` renders figures and tables from these outputs, and the Dash server starts.

## 3) Core calculations

### 3.1 Trade cash changes and transaction costs

In `pipeline.process_all_transactions()`:
- BUY and SELL rows are detected via `Omschrijving` containing `Koop` or `Verkoop`.
- Quantity is parsed from the `Omschrijving` string with regex `(?:Koop|Verkoop)\\s+([\\d.,]+)`.
- A "FEE" row is any row whose `Omschrijving` contains `Transactiekosten`.

Fee allocation rule:
- Total `Transactiekosten` on a given day are split equally across that day's BUY/SELL trades.
- Each trade gets `Transaction_Costs = daily_fee_total / number_of_trades_that_day`.

Gross and cash impact:
- `Gross_Value = abs(Unnamed: 8)`
- For BUY: `Cash_Change = -(Gross_Value + Transaction_Costs)`
- For SELL: `Cash_Change = +(Gross_Value - Transaction_Costs)`

This `Cash_Change` is used both for:
- The cash balance series (`Cash_Balance`)
- The benchmark simulation (section 3.4)

### 3.2 Price stitching (tickers with partial history)

Some tickers (e.g. UCITS variants) have limited history in Yahoo/yfinance. The project supports "stitching" older history from a proxy ticker in `config.py`:

```py
TICKER_PRICE_STITCHES = {
  "VUAA.DE": "VUSA.DE",
}
```

How stitching works in `pipeline.load_stock_data()`:
- If the proxy has earlier dates than the target ticker:
  - Find the first date where the target has a price.
  - Compute a scale factor to match the proxy price to the target on that overlap date.
  - For dates before the target start date, copy the proxy rows and scale non-volume columns.
  - Concatenate (proxy-early + target) into one time series.

Effect:
- Recent prices still use the real target ticker.
- Older dates are a best-effort approximation from a close proxy.

### 3.3 Actual portfolio value

In `pipeline.compute_portfolio_and_benchmark_values()`:
- Daily stock value:
  - `Stock_Value = sum_ticker( holdings_over_time[ticker] * price[ticker] )`
- Daily cash balance:
  - `Cash_Balance` is computed from **all** cash events in `all_cash_events` (trades, dividends, taxes, costs, interest, funding):
    - group by day -> cumulative sum
- `Actual_Portfolio_Value = Stock_Value + Cash_Balance`

This means the "actual portfolio" line includes:
- open positions marked-to-market
- cash leftover after trades
- dividends/taxes/costs/interest

### 3.4 Benchmark simulation ("VUSA.DE equiv. gain" / buy-and-hold line)

The benchmark is simulated as a single benchmark ticker with shares bought/sold using your **external cash flows**:
- External flows are taken from `funding_cashflow` (deposits/withdrawals).

Cash-equivalent handling:
- If a ticker is marked as cash-equivalent, its BUY/SELL cash changes are treated as "staying in cash" rather than being benchmark-invested.
- Concretely:
  - Daily cash-equivalent flow is derived from `trades_df.Cash_Change` for cash-equivalent tickers.
  - That flow is added to the benchmark's funding stream so that buying a cash-equivalent reduces benchmark buying power, and selling it restores buying power.
  - A separate `Cash_Equivalent_Balance` is tracked and added to the benchmark portfolio value (0% return).

Resulting outputs:
- `BH_Portfolio_Value` is a "what if you invested the same timing of cash into the benchmark" series, but with cash-equivalent tickers treated as 0% return cash.

Important nuance:
- Dividends/taxes/costs are not injected into the benchmark simulation (it's driven by deposits/withdrawals + cash-equivalent trade flows).
- That's intentional: the benchmark is meant as a buy-and-hold comparator based on invest/withdraw timing, not a full "replicate all cash events" model.

### 3.5 Holdings table calculations

The "Current Portfolio Holdings" table is built in `visuals.generate_holdings_content()`:
- Uses the last row of `holdings_over_time` to find non-zero positions.
- Uses latest prices to compute:
  - `Value = Quantity * Price`
- Uses `analytics.calculate_average_buy_prices()` (BUY trades, incl. transaction costs) to compute:
  - `Avg_Buy_Price`
  - `Total_Cost = Avg_Buy_Price * Quantity`
  - `Total_Gain_Loss = Value - Total_Cost`

Benchmark-equivalent per-position:
- For each ticker:
  - Treat each BUY cost as if it bought benchmark shares on that buy date.
  - Compare the value of those "simulated benchmark shares" at the latest benchmark price vs the original buy cost.
  - If the ticker is cash-equivalent, its benchmark-equivalent gain is forced to 0.

Dividend (12M) and YOC (12M):
- The table looks back 1 year from the latest cash event date and sums:
  - dividends (positive)
  - withholding tax (negative)
- `Net_Dividends_12M = gross + tax`
- `YOC (12M) = Net_Dividends_12M / Total_Cost`

### 3.6 Realized gains table

The "Realized Gains / Losses History" is built in `visuals.generate_realized_gains_table()`:
- Walks through each ticker's trades chronologically.
- Maintains a rolling "cost of shares" pool (average-cost style).
- For each SELL:
  - Computes realized P/L based on the proportional cost basis sold.
  - Simulates benchmark equivalent P/L for the same buy costs and sell dates.
  - Sets benchmark equivalent P/L to 0 for cash-equivalent tickers.

## 4) Dashboard interactions (Dash callbacks)

The UI has a few key controls in `app.py`:
- **Benchmark dropdown**: changes which ticker is used for benchmark computations/plots.
- **Date range picker**: slices the performance DataFrame and cash flows to the selected period.
- **Theme toggle**: switches Plotly template and CSS classes.
- **Cash equivalents selector + Save**:
  - Updates `CashEquivalent` values in `STOCK_INFO_FILE_PATH`.
  - Triggers recomputation so benchmark views treat those tickers as cash.
- **Missing price data banner** (optional):
  - If price CSVs are missing for tickers you traded, the UI can call `update_stock_data.download_ticker_data(...)`.

## 5) Optional data downloaders

### 5.1 `update_stock_data.py` (prices)
- Reads tickers from the mapping CSV.
- Downloads via `yfinance`.
- Writes one CSV per ticker into `DATA_FOLDER`.
- Cleans yfinance multi-index columns and rewrites legacy "duplicate ticker header" files to standard OHLCV.

### 5.2 `update_fundamentals.py` (fundamentals + split history)
- Fetches info and quarterly earnings via `yfinance`.
- Caches to `DATA_FOLDER/fundamentals/*.json`.
- Used by:
  - Split adjustment logic in `pipeline.apply_split_adjustments()`
  - Some "Stock Details" tab visuals (P/E, earnings, etc.) in `visuals.py`

## 6) Configuration and overrides

Default settings are in `config.py` (sample data paths so the repo runs on GitHub).

Quick switch (1 line):
- In `config.py`, set `DATA_PROFILE = "sample"` or `DATA_PROFILE = "personal"`.

Recommended for personal use:
- Copy `config_local.example.py` -> `config_local.py` and override local paths/port.
- `config_local.py` is ignored by git.

Environment variable overrides (no code edits):
- `DEGIRO_TRANSACTIONS_FILE`
- `DEGIRO_STOCK_INFO_FILE`
- `DEGIRO_DATA_FOLDER`
- `DEGIRO_DASH_PORT`
- `DEGIRO_PROFILE` (optional; `sample` / `personal`)
- `DEGIRO_PROMPT_TICKERS=1` (interactive mapping prompts)

## 7) Known limitations / design choices

- EUR-centric: non-EUR dividends/taxes are only included if a conversion can be matched.
- Benchmark is funding-driven: deposits/withdrawals (plus cash-equivalent trade flows) drive benchmark buys/sells; other cash events do not.
- Price stitching is approximate: proxy history is scaled and intended as "best available" for backfilling, not perfect replication.
