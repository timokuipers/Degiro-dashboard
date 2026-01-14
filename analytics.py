from typing import Optional

import numpy as np
import pandas as pd

try:
    import numpy_financial as npf
except ImportError:
    print("WARNING: numpy-financial is not installed. IRR will be skipped. Install with:")
    print("         pip install numpy-financial")
    npf = None

try:
    from scipy import stats
except ImportError:
    print("WARNING: scipy is not installed. Beta calculation will be skipped. Install with:")
    print("         pip install scipy")
    stats = None


def calculate_average_buy_prices(trades_df: pd.DataFrame) -> pd.Series:
    """Calculates the average buy price for each stock, including transaction costs."""
    buys_df = trades_df[trades_df["type"] == "BUY"].copy()
    if buys_df.empty:
        return pd.Series(dtype=float)

    buys_df["Total_Cost"] = buys_df["Gross_Value"] + buys_df["Transaction_Costs"]
    agg_buys = buys_df.groupby("Ticker").agg(
        total_quantity=("Quantity", "sum"),
        total_cost=("Total_Cost", "sum"),
    )
    agg_buys = agg_buys[agg_buys["total_quantity"] > 0]
    avg_prices = (agg_buys["total_cost"] / agg_buys["total_quantity"]).rename("Avg_Buy_Price")
    return avg_prices


def calculate_adjusted_daily_returns(portfolio_values: pd.Series, funding_cashflow: pd.DataFrame) -> pd.Series:
    """
    Calculates daily returns adjusted for external cash flows (TWR).
    r_t = (V_t - (V_{t-1} + Flow_t)) / V_{t-1}, where Flow includes only deposits/withdrawals.
    """
    df = pd.DataFrame({"end_value": portfolio_values})
    df["start_value"] = df["end_value"].shift(1)

    daily_funding = funding_cashflow.groupby(pd.to_datetime(funding_cashflow["DateTime"]).dt.normalize())[
        "Cash_Change"
    ].sum()
    df["funding"] = daily_funding.reindex(df.index, fill_value=0.0)

    df["return"] = (df["end_value"] - (df["start_value"] + df["funding"])) / df["start_value"]
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df["return"].dropna()


def calculate_sharpe_ratio(daily_returns: pd.Series, risk_free_rate: float = 0.03) -> Optional[float]:
    """Calculates the annualized Sharpe Ratio."""
    if daily_returns is None or daily_returns.empty:
        return None
    trading_days = 252
    daily_rf = risk_free_rate / trading_days
    excess_daily_returns = daily_returns - daily_rf
    std_dev = excess_daily_returns.std()
    if std_dev == 0:
        return None
    sharpe_ratio = np.sqrt(trading_days) * (excess_daily_returns.mean() / std_dev)
    return sharpe_ratio


def collapse_returns_to_index(daily_returns: pd.Series, target_index: pd.DatetimeIndex) -> pd.Series:
    """Compound daily TWR to a cumulative index, sample on target dates."""
    if daily_returns is None or daily_returns.empty:
        return pd.Series(dtype=float)
    cum = (1.0 + daily_returns).cumprod()
    cum.name = "cum_port"
    cum_on_target = cum.reindex(target_index, method="ffill")
    return cum_on_target.pct_change().dropna()


def calculate_beta(portfolio_daily_returns: pd.Series, benchmark_prices: pd.Series):
    """OLS of portfolio returns vs. benchmark returns on benchmark trading days."""
    if stats is None:
        return None

    bmk = benchmark_prices.dropna()
    r_bmk = bmk.pct_change().dropna()
    r_port_on_bmk = collapse_returns_to_index(portfolio_daily_returns, r_bmk.index)

    df = pd.concat([r_port_on_bmk, r_bmk], axis=1, join="inner").dropna()
    df.columns = ["portfolio", "benchmark"]

    if len(df) < 30 or df["benchmark"].var() < 1e-10:
        print("    Warning: Not enough data or no variance to estimate Beta.")
        return None

    res = stats.linregress(df["benchmark"], df["portfolio"])
    return res.slope, res.intercept, df


def calculate_annual_irr(
    funding_cashflow: pd.DataFrame,
    final_value: float,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> Optional[float]:
    """Calculates the annualized Internal Rate of Return (IRR)."""
    if npf is None:
        return None
    daily_flows = funding_cashflow.groupby(pd.to_datetime(funding_cashflow["DateTime"]).dt.normalize())[
        "Cash_Change"
    ].sum()
    cash_flow_series = daily_flows.reindex(
        pd.date_range(start=start_date, end=end_date, freq="D"), fill_value=0.0
    )
    cash_flow_series *= -1.0
    cash_flow_series.iloc[-1] += float(final_value)
    try:
        daily_irr = npf.irr(cash_flow_series.values)
        if pd.notna(daily_irr) and np.isfinite(daily_irr):
            return (1.0 + daily_irr) ** 365 - 1.0
    except Exception:
        return None
    return None


def compute_cagr_from_daily_returns(daily_returns: pd.Series) -> Optional[float]:
    """CAGR from a series of daily (flow-neutral) returns."""
    if daily_returns is None or daily_returns.empty:
        return None
    start, end = daily_returns.index.min(), daily_returns.index.max()
    total_return = (1.0 + daily_returns).prod() - 1.0
    years = max((end - start).days / 365.25, 1 / 365.25)
    return (1.0 + total_return) ** (1.0 / years) - 1.0


def compute_cagr_from_price_series(
    price_series: pd.Series,
    start_date: Optional[pd.Timestamp] = None,
    end_date: Optional[pd.Timestamp] = None,
) -> Optional[float]:
    """CAGR from a price series between start_date and end_date (inclusive)."""
    s = price_series.dropna()
    if start_date is not None:
        s = s[s.index >= start_date]
    if end_date is not None:
        s = s[s.index <= end_date]
    if s.empty or s.iloc[0] <= 0:
        return None
    years = max((s.index[-1] - s.index[0]).days / 365.25, 1 / 365.25)
    return (float(s.iloc[-1]) / float(s.iloc[0])) ** (1.0 / years) - 1.0
