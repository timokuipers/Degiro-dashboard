from typing import Dict, Iterable, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

try:
    from dash import dcc, html
except ImportError:
    import dash_core_components as dcc
    import dash_html_components as html

from analytics import (
    calculate_adjusted_daily_returns,
    calculate_annual_irr,
    calculate_average_buy_prices,
    calculate_beta,
    calculate_sharpe_ratio,
    compute_cagr_from_daily_returns,
    compute_cagr_from_price_series,
)
from fundamentals import load_cached_fundamentals
from helpers import _step, pick_price_column

PLOTLY_TEMPLATE_LIGHT = "degiro"
PLOTLY_TEMPLATE_DARK = "degiro_dark"


def _register_plotly_templates() -> None:
    pio.templates[PLOTLY_TEMPLATE_LIGHT] = go.layout.Template(pio.templates["plotly_white"])
    pio.templates[PLOTLY_TEMPLATE_DARK] = go.layout.Template(pio.templates["plotly_dark"])

    common_base = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    colorway_light = [
        "#4f46e5",
        "#0ea5e9",
        "#10b981",
        "#f59e0b",
        "#ef4444",
        "#a855f7",
        "#64748b",
    ]
    colorway_dark = [
        "#f4f4f5",
        "#e4e4e7",
        "#d4d4d8",
        "#a1a1aa",
        "#71717a",
        "#52525b",
        "#3f3f46",
    ]

    pio.templates[PLOTLY_TEMPLATE_LIGHT].layout.update(
        **common_base,
        colorway=colorway_light,
        font=dict(
            family='ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial',
            color="#0f172a",
        ),
        xaxis=dict(
            gridcolor="rgba(15, 23, 42, 0.08)",
            zerolinecolor="rgba(15, 23, 42, 0.16)",
            tickfont=dict(color="#0f172a"),
            titlefont=dict(color="#0f172a"),
        ),
        yaxis=dict(
            gridcolor="rgba(15, 23, 42, 0.08)",
            zerolinecolor="rgba(15, 23, 42, 0.16)",
            tickfont=dict(color="#0f172a"),
            titlefont=dict(color="#0f172a"),
        ),
        legend=dict(
            bgcolor="rgba(255,255,255,0.65)",
            bordercolor="rgba(15, 23, 42, 0.12)",
            borderwidth=1,
        ),
    )

    pio.templates[PLOTLY_TEMPLATE_DARK].layout.update(
        **common_base,
        colorway=colorway_dark,
        font=dict(
            family='ui-sans-serif, system-ui, -apple-system, "Segoe UI", Roboto, Helvetica, Arial',
            color="#e5e7eb",
        ),
        xaxis=dict(
            gridcolor="rgba(226, 232, 240, 0.12)",
            zerolinecolor="rgba(226, 232, 240, 0.20)",
            tickfont=dict(color="#e5e7eb"),
            titlefont=dict(color="#e5e7eb"),
        ),
        yaxis=dict(
            gridcolor="rgba(226, 232, 240, 0.12)",
            zerolinecolor="rgba(226, 232, 240, 0.20)",
            tickfont=dict(color="#e5e7eb"),
            titlefont=dict(color="#e5e7eb"),
        ),
        legend=dict(
            bgcolor="rgba(17,17,19,0.65)",
            bordercolor="rgba(226, 232, 240, 0.14)",
            borderwidth=1,
        ),
    )


_register_plotly_templates()


def _plotly_template(theme: Optional[str]) -> str:
    return PLOTLY_TEMPLATE_DARK if (theme or "").strip().lower() == "dark" else PLOTLY_TEMPLATE_LIGHT


def _detail_href(ticker: str) -> str:
    return f"/?tab=tab-stock&ticker={ticker}"


def _stat_card(
    label: str,
    value: str,
    *,
    value_style: Optional[dict] = None,
    note: Optional[str] = None,
    help_text: Optional[str] = None,
) -> html.Div:
    value_style = value_style or {}
    label_children = [html.Span(label)]
    if help_text:
        label_children.append(
            html.Span(
                "i",
                className="kpi-help",
                tabIndex=0,
                **{
                    "data-tooltip": help_text,
                    "aria-label": help_text,
                },
            )
        )
    children = [
        html.Div(label_children, className="stat-card__label"),
        html.Div(value, className="stat-card__value", style=value_style),
    ]
    if note:
        children.append(html.Div(note, className="stat-card__note"))
    return html.Div(children, className="stat-card")



def _get_fx_series(stock_dataframes: Dict[str, pd.DataFrame], base_ccy: Optional[str], quote_ccy: Optional[str]) -> Tuple[Optional[pd.Series], Optional[str]]:
    if not base_ccy or not quote_ccy:
        return None, None
    base = str(base_ccy).upper().strip()
    quote = str(quote_ccy).upper().strip()
    if base == quote:
        return None, None

    direct = f"{base}{quote}=X"
    inverse = f"{quote}{base}=X"

    if direct in stock_dataframes:
        df = stock_dataframes[direct]
        col = pick_price_column(df)
        return df[col].dropna(), direct

    if inverse in stock_dataframes:
        df = stock_dataframes[inverse]
        col = pick_price_column(df)
        series = df[col].replace(0, np.nan).dropna()
        series = (1.0 / series).replace([np.inf, -np.inf], np.nan).dropna()
        return series, inverse

    return None, None


def plot_performance_summary(
    final_plot_df: pd.DataFrame,
    benchmark_ticker: str,
    *,
    theme: Optional[str] = None,
) -> go.Figure:
    """Generates the performance summary plot and returns the Figure object."""
    _step("Starting Step 8.1: Generate Performance Summary Plot")
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=final_plot_df.index,
            y=final_plot_df["Net_Cash_Invested"],
            mode="lines",
            name="Your Net Cash Invested",
            line=dict(color="royalblue", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=final_plot_df.index,
            y=final_plot_df["BH_Portfolio_Value"],
            mode="lines",
            name=f'Buy & Hold "{benchmark_ticker}"',
            line=dict(color="darkorange", width=1),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=final_plot_df.index,
            y=final_plot_df["Actual_Portfolio_Value"],
            mode="lines",
            name="Your Actual Portfolio Value",
            line=dict(color="seagreen", width=1),
        )
    )
    fig.update_layout(
        title_text="Performance: Actual Portfolio vs. Buy-and-Hold Strategy",
        title_x=0.5,
        template=_plotly_template(theme),
        legend_title_text="Strategy",
        xaxis_title="Date",
        yaxis_title="Portfolio Value (€)",
        yaxis_tickformat="s",
        xaxis_rangeslider_visible=False,
    )
    print("    Performance plot ready.")
    return fig


def plot_cash_flow_statement(cash_flow_df: pd.DataFrame, *, theme: Optional[str] = None) -> go.Figure:
    """Generates an interactive cash flow bar chart and returns the Figure object."""
    _step("Starting Step 8.2: Generate Cash Flow Plot")
    fig = go.Figure()
    if cash_flow_df.empty:
        print("    Cash flow data is empty. Returning empty plot.")
        return fig

    type_styles = {
        "BUY": {"name": "Buys", "color": "crimson"},
        "SELL": {"name": "Sells", "color": "seagreen"},
        "DEPOSIT": {"name": "Deposits", "color": "royalblue"},
        "WITHDRAWAL": {"name": "Withdrawals", "color": "darkorange"},
        "DIVIDEND": {"name": "Dividends", "color": "limegreen"},
        "WITHHOLDING_TAX": {"name": "Withholding tax", "color": "tomato"},
        "INTEREST": {"name": "Interest", "color": "mediumpurple"},
        "COST": {"name": "Costs", "color": "lightcoral"},
    }

    bar_width_ms = 1 * 24 * 60 * 60 * 1000 * 2

    for tx_type, style in type_styles.items():
        df_subset = cash_flow_df[cash_flow_df["Type"] == tx_type]
        if not df_subset.empty:
            fig.add_trace(
                go.Bar(
                    x=df_subset["DateTime"].dt.date,
                    y=df_subset["Cash_Change"],
                    name=style["name"],
                    marker_color=style["color"],
                    width=bar_width_ms,
                    hovertemplate="<b>%{x|%d-%b-%Y}</b><br>%{customdata}<br>Amount: €%{y:,.2f}<extra></extra>",
                    customdata=df_subset["Description"],
                )
            )

    fig.update_layout(
        title_text="Interactive Cash Flow Transactions",
        title_x=0.5,
        template=_plotly_template(theme),
        barmode="group",
        legend_title_text="Transaction Types",
        yaxis_title="Transaction Value (€)",
        yaxis_tickformat="s",
        xaxis=dict(
            type="date",
            rangeslider=dict(visible=False),
            rangeselector=dict(
                buttons=list(
                    [
                        dict(count=6, label="6m", step="month", stepmode="backward"),
                        dict(label="YTD", step="year", stepmode="todate"),
                        dict(count=1, label="1y", step="year", stepmode="backward"),
                        dict(step="all"),
                    ]
                )
            ),
        ),
    )
    print("    Cash flow plot ready.")
    return fig


def generate_realized_gains_table(
    trades_df: pd.DataFrame,
    df_stock_info: pd.DataFrame,
    selected_benchmark: str,
    stock_dataframes: Dict[str, pd.DataFrame],
    full_date_range: pd.DatetimeIndex,
    cash_equivalent_tickers: Optional[Iterable[str]] = None,
) -> Optional[html.Div]:
    """Generates an HTML table of realized gains for every individual sell transaction."""
    _step("Starting Step 8.4: Generate Realized Gains Table")

    cash_equivalent_list = list(cash_equivalent_tickers) if cash_equivalent_tickers is not None else []
    cash_equivalent_set = set(
        pd.Series(cash_equivalent_list, dtype="string").dropna().astype(str).str.strip()
    )
    realized_gains_list = []

    benchmark_prices_df = stock_dataframes.get(selected_benchmark)
    if benchmark_prices_df is None:
        benchmark_price_series = pd.Series(dtype=float)
    else:
        bmk_price_col = pick_price_column(benchmark_prices_df)
        benchmark_price_series = benchmark_prices_df[bmk_price_col].reindex(full_date_range).ffill()

    for ticker in trades_df["Ticker"].unique():
        is_cash_equivalent = ticker in cash_equivalent_set
        ticker_trades = trades_df[trades_df["Ticker"] == ticker].sort_values("datetime")

        current_shares = 0.0
        total_cost_of_shares = 0.0
        total_simulated_benchmark_shares = 0.0

        for _, trade in ticker_trades.iterrows():
            if trade["type"] == "BUY":
                buy_cost = trade["Gross_Value"] + trade["Transaction_Costs"]
                current_shares += trade["Quantity"]
                total_cost_of_shares += buy_cost

                if not is_cash_equivalent:
                    benchmark_price_on_buy_date = benchmark_price_series.get(trade["date"], np.nan)
                    if pd.notna(benchmark_price_on_buy_date) and benchmark_price_on_buy_date > 0:
                        simulated_shares_bought = buy_cost / benchmark_price_on_buy_date
                        total_simulated_benchmark_shares += simulated_shares_bought

            elif trade["type"] == "SELL":
                if current_shares <= 0.001:
                    continue

                sold_quantity = trade["Quantity"]
                fraction_of_holding_sold = sold_quantity / current_shares

                cost_basis_of_sold_shares = total_cost_of_shares * fraction_of_holding_sold
                avg_buy_price_for_this_sale = cost_basis_of_sold_shares / sold_quantity if sold_quantity > 0 else 0

                benchmark_equiv_pl = 0.0
                if not is_cash_equivalent:
                    benchmark_price_on_sell_date = benchmark_price_series.get(trade["date"], np.nan)
                    if pd.notna(benchmark_price_on_sell_date):
                        benchmark_shares_to_liquidate = total_simulated_benchmark_shares * fraction_of_holding_sold
                        benchmark_proceeds = benchmark_shares_to_liquidate * benchmark_price_on_sell_date
                        benchmark_equiv_pl = benchmark_proceeds - cost_basis_of_sold_shares

                current_shares -= sold_quantity
                total_cost_of_shares -= cost_basis_of_sold_shares
                total_simulated_benchmark_shares *= (1 - fraction_of_holding_sold)

                proceeds = trade["Gross_Value"] - trade["Transaction_Costs"]
                realized_pl = proceeds - cost_basis_of_sold_shares
                alpha = realized_pl - benchmark_equiv_pl
                alpha_pct = (alpha / cost_basis_of_sold_shares * 100) if cost_basis_of_sold_shares > 0 else 0.0

                realized_gains_list.append(
                    {
                        "Ticker": ticker,
                        "Sell Date": trade["date"],
                        "Quantity Sold": sold_quantity,
                        "Avg Sell Price": (proceeds / sold_quantity) if sold_quantity > 0 else 0,
                        "Avg Buy Price": avg_buy_price_for_this_sale,
                        "Proceeds": proceeds,
                        "Cost Basis": cost_basis_of_sold_shares,
                        "Realized P/L": realized_pl,
                        "Benchmark Equiv. P/L": benchmark_equiv_pl,
                        "Alpha": alpha,
                        "Alpha %": alpha_pct,
                    }
                )

    if not realized_gains_list:
        return None

    realized_df = pd.DataFrame(realized_gains_list)
    realized_df = pd.merge(realized_df, df_stock_info, on="Ticker", how="left")
    realized_df["Product"] = realized_df["Product"].fillna(realized_df["Ticker"])
    realized_df = realized_df.sort_values(by="Sell Date", ascending=False)

    total_cost_basis = realized_df["Cost Basis"].sum()
    total_proceeds = realized_df["Proceeds"].sum()
    total_realized_pl = realized_df["Realized P/L"].sum()
    total_benchmark_pl = realized_df["Benchmark Equiv. P/L"].sum()
    total_alpha = realized_df["Alpha"].sum()
    overall_alpha_pct = (total_alpha / total_cost_basis * 100) if total_cost_basis > 0 else 0.0

    table_outer_style = {
        "width": "100%",
        "maxWidth": "none",
        "margin": "0 auto",
        "backgroundColor": "var(--surface)",
        "borderRadius": "12px",
        "boxShadow": "var(--shadow-sm)",
        "border": "1px solid var(--border)",
        "overflowX": "auto",
    }
    table_style = {"width": "100%", "borderCollapse": "separate", "borderSpacing": "0"}
    header_cell = {
        "padding": "8px 10px",
        "backgroundColor": "var(--surface-2)",
        "borderBottom": "1px solid var(--border)",
        "fontSize": "16px",
        "letterSpacing": "0.02em",
        "fontWeight": "600",
        "textTransform": "uppercase",
        "color": "var(--muted-2)",
        "textAlign": "left",
    }
    header_cell_right = {**header_cell, "textAlign": "right"}
    header_cell_center = {**header_cell, "textAlign": "center"}
    cell_base = {
        "padding": "8px 10px",
        "borderBottom": "1px solid var(--border)",
        "fontSize": "17px",
        "lineHeight": "1.3",
        "color": "var(--text)",
    }
    cell_left = {**cell_base, "textAlign": "left"}
    cell_right = {**cell_base, "textAlign": "right", "fontVariantNumeric": "tabular-nums"}
    cell_center = {**cell_base, "textAlign": "center"}
    link_style = {"color": "var(--text)", "textDecoration": "none", "fontWeight": "600"}

    header = [
        html.Thead(
            html.Tr(
                [
                    html.Th("Product", style=header_cell),
                    html.Th("Sell Date", style=header_cell_center),
                    html.Th("Qty Sold", style=header_cell_right),
                    html.Th("Avg. Buy", style=header_cell_right),
                    html.Th("Avg. Sell", style=header_cell_right),
                    html.Th("Cost Basis", style=header_cell_right),
                    html.Th("Proceeds", style=header_cell_right),
                    html.Th("Realized P/L", style=header_cell_right),
                    html.Th(f"{selected_benchmark} Equiv. P/L", style=header_cell_right),
                    html.Th("Alpha", style=header_cell_right),
                    html.Th("Alpha %", style=header_cell_right),
                ]
            )
        )
    ]

    rows = []
    for row_idx, (_, row) in enumerate(realized_df.iterrows()):
        row_style = {"backgroundColor": "var(--surface-2)" if row_idx % 2 else "var(--surface)"}
        pl_style = {"color": "green" if row["Realized P/L"] >= 0 else "red", "fontWeight": "600"}
        bench_pl_style = {"color": "green" if row["Benchmark Equiv. P/L"] >= 0 else "red"}
        alpha_style = {"color": "green" if row["Alpha"] >= 0 else "red", "fontWeight": "600"}
        alpha_pct_style = {"color": "green" if row["Alpha %"] >= 0 else "red", "fontWeight": "600"}
        rows.append(
            html.Tr(
                [
                    html.Td(
                        dcc.Link(row["Product"], href=_detail_href(str(row["Ticker"])), style=link_style),
                        style=cell_left,
                    ),
                    html.Td(row["Sell Date"].strftime("%Y-%m-%d"), style=cell_center),
                    html.Td(f"{row['Quantity Sold']:,.2f}", style=cell_right),
                    html.Td(f"€{row['Avg Buy Price']:,.2f}", style=cell_right),
                    html.Td(f"€{row['Avg Sell Price']:,.2f}", style=cell_right),
                    html.Td(f"€{row['Cost Basis']:,.2f}", style=cell_right),
                    html.Td(f"€{row['Proceeds']:,.2f}", style=cell_right),
                    html.Td(f"€{row['Realized P/L']:,.2f}", style={**cell_right, **pl_style}),
                    html.Td(
                        f"€{row['Benchmark Equiv. P/L']:,.2f}",
                        style={**cell_right, **bench_pl_style},
                    ),
                    html.Td(f"€{row['Alpha']:,.2f}", style={**cell_right, **alpha_style}),
                    html.Td(f"{row['Alpha %']:.2f}%", style={**cell_right, **alpha_pct_style}),
                ],
                style=row_style,
            )
        )

    footer_base = {
        **cell_right,
        "fontWeight": "600",
        "borderTop": "2px solid var(--border)",
        "backgroundColor": "var(--surface-2)",
        "borderBottom": "none",
    }
    footer_left = {**footer_base, "textAlign": "right"}
    pl_style_total = {**footer_base, "color": "green" if total_realized_pl >= 0 else "red"}
    bench_pl_style_total = {**footer_base, "color": "green" if total_benchmark_pl >= 0 else "red"}
    alpha_style_total = {**footer_base, "color": "green" if total_alpha >= 0 else "red"}
    alpha_pct_style_total = {**footer_base, "color": "green" if overall_alpha_pct >= 0 else "red"}

    footer = [
        html.Tfoot(
            html.Tr(
                [
                    html.Td("Totals:", colSpan=5, style=footer_left),
                    html.Td(f"€{total_cost_basis:,.2f}", style=footer_base),
                    html.Td(f"€{total_proceeds:,.2f}", style=footer_base),
                    html.Td(f"€{total_realized_pl:,.2f}", style=pl_style_total),
                    html.Td(f"€{total_benchmark_pl:,.2f}", style=bench_pl_style_total),
                    html.Td(f"€{total_alpha:,.2f}", style=alpha_style_total),
                    html.Td(f"{overall_alpha_pct:.2f}%", style=alpha_pct_style_total),
                ]
            )
        )
    ]

    table = html.Table(
        header + [html.Tbody(rows)] + footer,
        style=table_style,
    )

    summary_cards = html.Div(
        [
            _stat_card(
                "Total Realized P/L",
                f"€{total_realized_pl:,.2f}",
                value_style={"color": "green" if total_realized_pl >= 0 else "red"},
                help_text=(
                    "Profit or loss from closed positions (SELL trades), after transaction costs. "
                    "Unrealized gains are not included."
                ),
            ),
            _stat_card(
                f"{selected_benchmark} Equiv. P/L",
                f"€{total_benchmark_pl:,.2f}",
                value_style={"color": "green" if total_benchmark_pl >= 0 else "red"},
                help_text=(
                    "Approximate profit/loss you would have realized if each buy cost was invested in the benchmark "
                    "instead, then liquidated on the same sell dates."
                ),
            ),
            _stat_card(
                "Total Alpha",
                f"€{total_alpha:,.2f}",
                value_style={"color": "green" if total_alpha >= 0 else "red"},
                help_text=(
                    "Difference between your realized P/L and the benchmark-equivalent realized P/L. "
                    "Positive means outperformance."
                ),
            ),
            _stat_card(
                "Alpha %",
                f"{overall_alpha_pct:.2f}%",
                value_style={"color": "green" if overall_alpha_pct >= 0 else "red"},
                help_text="Total alpha divided by the total cost basis of the sold shares.",
            ),
        ],
        className="card-grid",
        style={"marginTop": "16px"},
    )

    print(f"    Realized gains table created with {len(realized_df)} entries and totals.")
    return html.Div(
        [
            html.H3(
                "Realized Gains / Losses History",
                style={
                    "textAlign": "center",
                    "fontSize": "26px",
                    "letterSpacing": "0.02em",
                    "padding": "18px 0",
                    "marginTop": "26px",
                    "borderTop": "1px solid var(--border)",
                },
            ),
            summary_cards,
            html.Div([table], style=table_outer_style),
        ]
    )


def generate_holdings_content(
    holdings_over_time: pd.DataFrame,
    stock_dataframes: Dict[str, pd.DataFrame],
    df_stock_info: pd.DataFrame,
    trades_df: pd.DataFrame,
    selected_benchmark: str,
    full_date_range: pd.DatetimeIndex,
    performance_df: Optional[pd.DataFrame] = None,
    all_cash_events: Optional[pd.DataFrame] = None,
    *,
    cash_equivalent_tickers: Optional[Iterable[str]] = None,
) -> html.Div:
    """Generates the entire holdings tab content, including current holdings and realized gains."""
    _step(f"Starting Step 8.3: Generate Holdings Tab Content for benchmark '{selected_benchmark}'")

    cash_equivalent_list = list(cash_equivalent_tickers) if cash_equivalent_tickers is not None else []
    cash_equivalent_set = set(pd.Series(cash_equivalent_list, dtype="string").dropna().astype(str).str.strip())

    # --- Part 1: Current Holdings ---
    avg_buy_prices = calculate_average_buy_prices(trades_df)
    current_holdings = holdings_over_time.iloc[-1][holdings_over_time.iloc[-1] > 0.01].copy()

    if current_holdings.empty:
        current_holdings_component = html.Div(
            html.P("No current holdings to display."),
            style={"textAlign": "center", "padding": "20px"},
        )
    else:
        df = pd.DataFrame(current_holdings).reset_index()
        df.columns = ["Ticker", "Quantity"]
        df = pd.merge(df, df_stock_info, on="Ticker", how="left")

        get_price = (
            lambda ticker: stock_dataframes[ticker][pick_price_column(stock_dataframes[ticker])].iloc[-1]
            if ticker in stock_dataframes
            else 0.0
        )
        df["Price"] = df["Ticker"].apply(get_price)
        df["Value"] = df["Quantity"] * df["Price"]
        df["Product"] = df["Product"].fillna(df["Ticker"])

        df = pd.merge(df, avg_buy_prices, on="Ticker", how="left").fillna({"Avg_Buy_Price": 0})
        df["Total_Cost"] = df["Avg_Buy_Price"] * df["Quantity"]
        df["Total_Gain_Loss"] = df["Value"] - df["Total_Cost"]
        df["Gain_Loss_Pct"] = np.where(
            df["Total_Cost"] > 0, (df["Total_Gain_Loss"] / df["Total_Cost"]) * 100, 0
        )

        df["Net_Dividends_12M"] = 0.0
        df["Yield_On_Cost_12M"] = 0.0
        if all_cash_events is not None and not all_cash_events.empty and "Ticker" in all_cash_events.columns:
            events = all_cash_events.copy()
            events["DateTime"] = pd.to_datetime(events["DateTime"], errors="coerce")
            events = events.dropna(subset=["DateTime"])
            events["Cash_Change"] = pd.to_numeric(events["Cash_Change"], errors="coerce")
            events = events.dropna(subset=["Cash_Change"])
            if not events.empty:
                as_of = events["DateTime"].max().normalize()
                start = as_of - pd.DateOffset(years=1)
                window = events[events["DateTime"] >= start]
                div = window[(window["Type"] == "DIVIDEND") & window["Ticker"].notna()]
                tax = window[(window["Type"] == "WITHHOLDING_TAX") & window["Ticker"].notna()]
                gross_by_ticker = div.groupby(div["Ticker"].astype("string").str.strip())["Cash_Change"].sum()
                tax_by_ticker = tax.groupby(tax["Ticker"].astype("string").str.strip())["Cash_Change"].sum()
                net_by_ticker = gross_by_ticker.add(tax_by_ticker, fill_value=0.0)
                df["Net_Dividends_12M"] = df["Ticker"].astype("string").str.strip().map(net_by_ticker).fillna(0.0)
                df["Yield_On_Cost_12M"] = np.where(
                    df["Total_Cost"] > 0, (df["Net_Dividends_12M"] / df["Total_Cost"]) * 100, 0.0
                )

        benchmark_prices = stock_dataframes.get(selected_benchmark)
        if benchmark_prices is None:
            df["Benchmark_Equiv_Gain_Loss"] = "N/A"
        else:
            bmk_price_col = pick_price_column(benchmark_prices)
            benchmark_price_series = benchmark_prices[bmk_price_col].reindex(full_date_range).ffill()
            latest_benchmark_price = benchmark_price_series.iloc[-1]

            buys_df = trades_df[trades_df["type"] == "BUY"].copy()
            buys_df["Total_Cost"] = buys_df["Gross_Value"] + buys_df["Transaction_Costs"]

            benchmark_gains = {}
            for ticker in df["Ticker"]:
                if ticker in cash_equivalent_set:
                    benchmark_gains[ticker] = 0.0
                    continue
                ticker_buys = buys_df[buys_df["Ticker"] == ticker].join(
                    benchmark_price_series.rename("Benchmark_Price"), on="date"
                )
                ticker_buys["Simulated_Benchmark_Shares"] = np.where(
                    ticker_buys["Benchmark_Price"] > 0,
                    ticker_buys["Total_Cost"] / ticker_buys["Benchmark_Price"],
                    0,
                )
                benchmark_gains[ticker] = (
                    ticker_buys["Simulated_Benchmark_Shares"].sum() * latest_benchmark_price
                ) - ticker_buys["Total_Cost"].sum()
            df["Benchmark_Equiv_Gain_Loss"] = df["Ticker"].map(benchmark_gains).fillna(0)

        total_portfolio_value = df["Value"].sum()
        df["% of Portfolio"] = (df["Value"] / total_portfolio_value) * 100 if total_portfolio_value > 0 else 0
        df_display = df.sort_values(by="Value", ascending=False)

        table_outer_style = {
            "width": "100%",
            "maxWidth": "none",
            "margin": "0 auto",
            "backgroundColor": "var(--surface)",
            "borderRadius": "12px",
            "boxShadow": "var(--shadow-sm)",
            "border": "1px solid var(--border)",
            "overflowX": "auto",
        }
        table_style = {"width": "100%", "borderCollapse": "separate", "borderSpacing": "0"}
        header_cell = {
            "padding": "8px 10px",
            "backgroundColor": "var(--surface-2)",
            "borderBottom": "1px solid var(--border)",
            "fontSize": "16px",
            "letterSpacing": "0.02em",
            "fontWeight": "600",
            "textTransform": "uppercase",
            "color": "var(--muted-2)",
            "textAlign": "left",
        }
        header_cell_right = {**header_cell, "textAlign": "right"}
        header_cell_center = {**header_cell, "textAlign": "center"}
        cell_base = {
            "padding": "8px 10px",
            "borderBottom": "1px solid var(--border)",
            "fontSize": "17px",
            "lineHeight": "1.3",
            "color": "var(--text)",
        }
        cell_left = {**cell_base, "textAlign": "left"}
        cell_right = {**cell_base, "textAlign": "right", "fontVariantNumeric": "tabular-nums"}
        cell_center = {**cell_base, "textAlign": "center"}
        link_style = {"color": "var(--text)", "textDecoration": "none", "fontWeight": "600"}

        header = [
            html.Thead(
                html.Tr(
                    [
                        html.Th("Product", style=header_cell),
                        html.Th("Ticker", style=header_cell_center),
                        html.Th("Quantity", style=header_cell_right),
                        html.Th("Last Price", style=header_cell_right),
                        html.Th("Avg. Buy", style=header_cell_right),
                        html.Th("Value", style=header_cell_right),
                        html.Th("Total Gain/Loss", style=header_cell_right),
                        html.Th("Gain %", style=header_cell_right),
                        html.Th("Net Div (12M)", style=header_cell_right),
                        html.Th("YOC (12M)", style=header_cell_right),
                        html.Th(f"{selected_benchmark} Gain", style=header_cell_right),
                        html.Th("% Portfolio", style=header_cell_right),
                    ]
                )
            )
        ]

        rows = []
        for row_idx, (_, row) in enumerate(df_display.iterrows()):
            row_style = {"backgroundColor": "var(--surface-2)" if row_idx % 2 else "var(--surface)"}
            gain_style = {"color": "green" if row["Total_Gain_Loss"] >= 0 else "red", "fontWeight": "600"}
            bench_style = {"color": "green" if row["Benchmark_Equiv_Gain_Loss"] >= 0 else "red"}
            rows.append(
                html.Tr(
                    [
                        html.Td(
                            dcc.Link(row["Product"], href=_detail_href(str(row["Ticker"])), style=link_style),
                            style=cell_left,
                        ),
                        html.Td(
                            dcc.Link(row["Ticker"], href=_detail_href(str(row["Ticker"])), style=link_style),
                            style=cell_center,
                        ),
                        html.Td(f"{row['Quantity']:,.2f}", style=cell_right),
                        html.Td(f"€{row['Price']:,.2f}", style=cell_right),
                        html.Td(f"€{row['Avg_Buy_Price']:,.2f}", style=cell_right),
                        html.Td(f"€{row['Value']:,.2f}", style={**cell_right, "fontWeight": "600"}),
                        html.Td(f"€{row['Total_Gain_Loss']:,.2f}", style={**cell_right, **gain_style}),
                        html.Td(f"{row['Gain_Loss_Pct']:.2f}%", style={**cell_right, **gain_style}),
                        html.Td(f"€{row['Net_Dividends_12M']:,.2f}", style=cell_right),
                        html.Td(f"{row['Yield_On_Cost_12M']:.2f}%", style=cell_right),
                        html.Td(
                            f"€{row['Benchmark_Equiv_Gain_Loss']:,.2f}",
                            style={**cell_right, **bench_style},
                        ),
                        html.Td(f"{row['% of Portfolio']:.2f}%", style=cell_right),
                    ],
                    style=row_style,
                )
            )

        footer_base = {
            **cell_right,
            "fontWeight": "600",
            "borderTop": "2px solid var(--border)",
            "backgroundColor": "var(--surface-2)",
            "borderBottom": "none",
        }
        footer_left = {**footer_base, "textAlign": "right"}
        footer_center = {**footer_base, "textAlign": "center"}
        table_footer = html.Tfoot(
            html.Tr(
                [
                    html.Td("Totals:", colSpan=5, style=footer_left),
                    html.Td(f"€{df['Value'].sum():,.2f}", style=footer_base),
                    html.Td(
                        f"€{df['Total_Gain_Loss'].sum():,.2f}",
                        style={**footer_base, "color": "green" if df['Total_Gain_Loss'].sum() >= 0 else "red"},
                    ),
                    html.Td("—", style=footer_base),
                    html.Td(f"€{df['Net_Dividends_12M'].sum():,.2f}", style=footer_base),
                    html.Td("—", style=footer_base),
                    html.Td(
                        f"€{df['Benchmark_Equiv_Gain_Loss'].sum():,.2f}",
                        style={
                            **footer_base,
                            "color": "green" if df['Benchmark_Equiv_Gain_Loss'].sum() >= 0 else "red",
                        },
                    ),
                    html.Td("100.00%", style=footer_center),
                ]
            )
        )

        holdings_value = total_portfolio_value
        holdings_cost = df["Total_Cost"].sum()
        holdings_gain = df["Total_Gain_Loss"].sum()
        holdings_benchmark_gain = df["Benchmark_Equiv_Gain_Loss"].sum()

        if performance_df is not None and not performance_df.empty:
            portfolio_value = float(performance_df["Actual_Portfolio_Value"].iloc[-1])
            net_cash_invested = float(performance_df["Net_Cash_Invested"].iloc[-1])
            total_gain_loss = portfolio_value - net_cash_invested
            total_benchmark_gain_loss = float(performance_df["BH_Portfolio_Value"].iloc[-1]) - net_cash_invested
            value_label = "Portfolio Value (incl cash)"
            cost_label = "Net Cash Invested"
        else:
            portfolio_value = holdings_value
            net_cash_invested = holdings_cost
            total_gain_loss = holdings_gain
            total_benchmark_gain_loss = holdings_benchmark_gain
            value_label = "Total Value"
            cost_label = "Total Cost"

        gain_value_style = {"color": "green" if total_gain_loss >= 0 else "red"}
        bench_value_style = {"color": "green" if total_benchmark_gain_loss >= 0 else "red"}

        if performance_df is not None and not performance_df.empty:
            value_help = "Total portfolio value including cash at the end of the selected period."
            cost_help = "Net cash invested (deposits minus withdrawals) over the selected period."
            gain_help = "Portfolio value minus net cash invested."
            benchmark_help = (
                "What your gain would be if the same cash flows had been invested in the benchmark instead. "
                "Tickers marked as cash-equivalent are treated as cash (0% return) in the benchmark simulation."
            )
        else:
            value_help = "Total market value of your current holdings (excludes cash)."
            cost_help = "Total cost basis of your current holdings (excludes cash)."
            gain_help = "Unrealized gain/loss on current holdings (value minus cost basis)."
            benchmark_help = (
                "Unrealized gain/loss you would have had if you bought the benchmark instead (approx.). "
                "Tickers marked as cash-equivalent contribute 0 here."
            )

        summary_cards = html.Div(
            [
                _stat_card(value_label, f"€{portfolio_value:,.2f}", help_text=value_help),
                _stat_card(cost_label, f"€{net_cash_invested:,.2f}", help_text=cost_help),
                _stat_card(
                    "Your Total Gain",
                    f"€{total_gain_loss:,.2f}",
                    value_style=gain_value_style,
                    help_text=gain_help,
                ),
                _stat_card(
                    f"{selected_benchmark} Equiv. Gain",
                    f"€{total_benchmark_gain_loss:,.2f}",
                    value_style=bench_value_style,
                    help_text=benchmark_help,
                ),
            ],
            className="card-grid",
        )

        table = html.Table(
            header + [html.Tbody(rows)] + [table_footer],
            style=table_style,
        )

        current_holdings_component = html.Div(
            [
                html.H3(
                    "Current Portfolio Holdings",
                    style={
                        "textAlign": "center",
                        "fontSize": "26px",
                         "letterSpacing": "0.02em",
                         "padding": "18px 0",
                         "marginTop": "10px",
                         "borderBottom": "1px solid var(--border)",
                     },
                 ),
                summary_cards,
                html.Div([table], style=table_outer_style),
            ]
        )

    # --- Part 2: Realized Gains from Sells ---
    realized_gains_component = generate_realized_gains_table(
        trades_df,
        df_stock_info,
        selected_benchmark,
        stock_dataframes,
        full_date_range,
        cash_equivalent_tickers=cash_equivalent_set,
    )

    # --- Part 3: Combine and Return ---
    final_content = [current_holdings_component]
    if realized_gains_component:
        final_content.append(realized_gains_component)

    print("    Holdings tab content (current and realized) is ready.")
    return html.Div(final_content)


def generate_beta_scatter_plot(
    returns_df: pd.DataFrame, beta: float, alpha: float, benchmark_ticker: str, *, theme: Optional[str] = None
) -> go.Figure:
    """Generates a scatter plot of portfolio vs benchmark returns."""
    if returns_df is None or beta is None:
        return go.Figure().update_layout(title_text="Beta Calculation: Not enough data", title_x=0.5)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=returns_df["benchmark"],
            y=returns_df["portfolio"],
            mode="markers",
            name="Daily Returns",
            marker=dict(opacity=0.5),
            hovertemplate="Benchmark: %{x:.2%}<br>Portfolio: %{y:.2%}<extra></extra>",
        )
    )

    x_range = np.linspace(returns_df["benchmark"].min(), returns_df["benchmark"].max(), 100)
    y_range = alpha + beta * x_range
    fig.add_trace(
        go.Scatter(x=x_range, y=y_range, mode="lines", name=f"Regression (β={beta:.2f}, α={alpha:.2%})")
    )

    fig.update_layout(
        title=f"Portfolio vs. {benchmark_ticker} Daily Returns",
        title_x=0.5,
        xaxis_title=f"{benchmark_ticker} Daily Return",
        yaxis_title="Portfolio Daily Return",
        xaxis_tickformat=".1%",
        yaxis_tickformat=".1%",
        template=_plotly_template(theme),
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
    )
    return fig


def analyze_volatility_drivers(
    performance_df: pd.DataFrame,
    funding_cashflow: pd.DataFrame,
    stock_dataframes: Dict[str, pd.DataFrame],
    benchmark_ticker: str,
    *,
    theme: Optional[str] = None,
) -> Tuple[go.Figure, html.Div]:
    """Identifies specific data points (days) causing high volatility/low Sharpe."""
    port_returns = calculate_adjusted_daily_returns(performance_df["Actual_Portfolio_Value"], funding_cashflow)

    bmk_df = stock_dataframes.get(benchmark_ticker)
    if bmk_df is not None:
        price_col = pick_price_column(bmk_df)
        bmk_returns = bmk_df[price_col].pct_change().dropna()
        combined = pd.DataFrame({"Portfolio": port_returns, "Benchmark": bmk_returns}).dropna()
    else:
        combined = pd.DataFrame({"Portfolio": port_returns, "Benchmark": 0})

    is_dark = (theme or "").strip().lower() == "dark"
    benchmark_line_color = "rgba(148, 163, 184, 0.35)" if is_dark else "lightgrey"
    portfolio_line_color = "#e4e4e7" if is_dark else "#4f46e5"

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=combined.index,
            y=combined["Benchmark"],
            mode="lines",
            name=f"{benchmark_ticker} Daily Move",
            line=dict(color=benchmark_line_color, width=1),
            opacity=0.6,
        )
    )
    fig.add_trace(
        go.Scatter(
            x=combined.index,
            y=combined["Portfolio"],
            mode="lines",
            name="Your Daily Move",
            line=dict(color=portfolio_line_color, width=1),
        )
    )

    extreme_mask = np.abs(combined["Portfolio"]) > 0.025
    extremes = combined[extreme_mask]

    fig.add_trace(
        go.Scatter(
            x=extremes.index,
            y=extremes["Portfolio"],
            mode="markers",
            name="High Volatility Days (>2.5%)",
            marker=dict(color="red", size=8, symbol="x-open"),
            text=[f"Date: {d.date()}<br>Move: {v:.2%}" for d, v in extremes["Portfolio"].items()],
            hovertemplate="%{text}<extra></extra>",
        )
    )

    fig.update_layout(
        title="Volatility Scanner: Timeline of Extreme Moves",
        yaxis_title="Daily % Change",
        yaxis_tickformat=".1%",
        template=_plotly_template(theme),
        hovermode="x unified",
    )

    combined["Absolute_Deviation"] = abs(combined["Portfolio"] - combined["Portfolio"].mean())
    top_vol_days = combined.sort_values(by="Absolute_Deviation", ascending=False).head(10).copy()

    header = [
        html.Thead(
            html.Tr(
                [
                    html.Th("Date"),
                    html.Th("Your Move"),
                    html.Th(f"{benchmark_ticker} Move"),
                    html.Th("Difference"),
                ]
            )
        )
    ]

    rows = []
    for date, row in top_vol_days.iterrows():
        diff = row["Portfolio"] - row["Benchmark"]
        color = "red" if row["Portfolio"] < 0 else "blue"
        rows.append(
            html.Tr(
                [
                    html.Td(date.strftime("%Y-%m-%d")),
                    html.Td(f"{row['Portfolio']:.2%}", style={"color": color, "fontWeight": "bold"}),
                    html.Td(f"{row['Benchmark']:.2%}"),
                    html.Td(f"{diff:+.2%}"),
                ]
            )
        )

    table = html.Div(
        [
            html.H4("Top 10 Days Causing High Volatility", style={"textAlign": "center", "marginTop": "20px"}),
            html.Table(
                header + [html.Tbody(rows)],
                style={
                     "width": "80%",
                     "margin": "auto",
                     "borderCollapse": "collapse",
                     "textAlign": "center",
                     "border": "1px solid var(--border)",
                 },
             ),
         ]
     )

    return fig, table


def generate_performance_summary_panel(
    performance_df: pd.DataFrame,
    funding_cashflow: pd.DataFrame,
    benchmark_ticker: str,
    stock_dataframes: Dict[str, pd.DataFrame],
    full_date_range: pd.DatetimeIndex,
    trades_df: Optional[pd.DataFrame] = None,
    all_cash_events: Optional[pd.DataFrame] = None,
) -> tuple:
    """Generates a Div with IRR/Beta/CAGR cards and returns (panel, beta_df, beta, alpha)."""
    _step("Starting Step 8.5: Generate Performance Summary Panel")
    if performance_df.empty:
        return html.Div(), None, None, None

    start_date, end_date = performance_df.index.min(), performance_df.index.max()

    final_actual_value = performance_df["Actual_Portfolio_Value"].iloc[-1]
    actual_irr = calculate_annual_irr(funding_cashflow, final_actual_value, start_date, end_date)
    final_benchmark_value = performance_df["BH_Portfolio_Value"].iloc[-1]
    benchmark_irr = calculate_annual_irr(funding_cashflow, final_benchmark_value, start_date, end_date)

    actual_irr_str = f"{actual_irr*100:.2f}%" if actual_irr is not None else "N/A"
    benchmark_irr_str = f"{benchmark_irr*100:.2f}%" if benchmark_irr is not None else "N/A"
    irr_alpha, irr_alpha_str = None, "N/A"
    if actual_irr is not None and benchmark_irr is not None:
        irr_alpha = actual_irr - benchmark_irr
        irr_alpha_str = f"{irr_alpha*100:.2f}%"

    portfolio_returns = calculate_adjusted_daily_returns(performance_df["Actual_Portfolio_Value"], funding_cashflow)

    sharpe = calculate_sharpe_ratio(portfolio_returns, risk_free_rate=0.035)
    sharpe_str = f"{sharpe:.2f}" if sharpe is not None else "N/A"
    sharpe_style = {"fontWeight": "bold"}
    if sharpe is not None:
        if sharpe >= 1:
            sharpe_style["color"] = "green"
        elif sharpe < 0:
            sharpe_style["color"] = "red"

    portfolio_cagr = compute_cagr_from_daily_returns(portfolio_returns)
    portfolio_cagr_str = f"{portfolio_cagr*100:.2f}%" if portfolio_cagr is not None else "N/A"

    beta, alpha, beta_returns_df = None, None, None
    benchmark_df = stock_dataframes.get(benchmark_ticker)
    benchmark_cagr_str = "N/A"
    if benchmark_df is not None:
        bmk_price_col = pick_price_column(benchmark_df)
        bmk_px = benchmark_df[bmk_price_col]

        if not portfolio_returns.empty:
            bmk_cagr = compute_cagr_from_price_series(
                bmk_px, start_date=portfolio_returns.index.min(), end_date=portfolio_returns.index.max()
            )
            if bmk_cagr is not None:
                benchmark_cagr_str = f"{bmk_cagr*100:.2f}%"

        beta_result = calculate_beta(portfolio_returns, bmk_px)
        if beta_result:
            beta, alpha, beta_returns_df = beta_result

    beta_str = f"{beta:.2f}" if beta is not None else "N/A"
    actual_value_style = {}
    if actual_irr is not None:
        actual_value_style["color"] = "green" if actual_irr >= 0 else "red"

    benchmark_value_style = {}
    if benchmark_irr is not None:
        benchmark_value_style["color"] = "green" if benchmark_irr >= 0 else "red"

    alpha_value_style = {}
    if irr_alpha is not None:
        alpha_value_style["color"] = "green" if irr_alpha >= 0 else "red"

    primary_grid = html.Div(
        [
            _stat_card(
                "Your IRR (MWR)",
                actual_irr_str,
                value_style=actual_value_style,
                help_text="Money-weighted return (IRR): annualized return that accounts for the timing of deposits and withdrawals.",
            ),
            _stat_card(
                f"{benchmark_ticker} IRR (MWR)",
                benchmark_irr_str,
                value_style=benchmark_value_style,
                help_text="IRR of a buy-and-hold benchmark strategy using the same cash flow timing as your portfolio.",
            ),
            _stat_card(
                "MWR Alpha",
                irr_alpha_str,
                value_style=alpha_value_style,
                help_text="Your IRR minus benchmark IRR. Positive means outperformance on a cash-flow-adjusted basis.",
            ),
            _stat_card(
                "Sharpe Ratio",
                sharpe_str,
                value_style=sharpe_style,
                help_text="Risk-adjusted return: (return - risk-free rate) divided by volatility. Higher is better.",
            ),
            _stat_card(
                "Portfolio CAGR (TWR)",
                portfolio_cagr_str,
                help_text="Time-weighted CAGR of the portfolio. This measures growth while minimizing the effect of external cash flows.",
            ),
            _stat_card(
                f"{benchmark_ticker} CAGR (TWR)",
                benchmark_cagr_str,
                help_text="CAGR of the benchmark over the same date range.",
            ),
            _stat_card(
                "Portfolio Beta",
                beta_str,
                help_text="Sensitivity to benchmark moves. 1.0 ~ moves like the benchmark; >1 more volatile; <1 less volatile.",
            ),
        ],
        className="card-grid",
    )

    income_cost_grid = html.Div()
    if all_cash_events is not None and not all_cash_events.empty:
        ev = all_cash_events.copy()
        ev["DateTime"] = pd.to_datetime(ev["DateTime"], errors="coerce")
        ev = ev.dropna(subset=["DateTime"])
        ev = ev[(ev["DateTime"] >= start_date) & (ev["DateTime"] <= end_date)]
        ev["Cash_Change"] = pd.to_numeric(ev["Cash_Change"], errors="coerce")
        ev = ev.dropna(subset=["Cash_Change"])

        gross_div = float(ev.loc[ev["Type"] == "DIVIDEND", "Cash_Change"].sum())
        with_tax = float(ev.loc[ev["Type"] == "WITHHOLDING_TAX", "Cash_Change"].sum())
        other_costs = float(ev.loc[ev["Type"] == "COST", "Cash_Change"].sum())
        interest = float(ev.loc[ev["Type"] == "INTEREST", "Cash_Change"].sum())
        net_div = gross_div + with_tax

        trade_fees = None
        if trades_df is not None and not trades_df.empty and "Transaction_Costs" in trades_df.columns:
            tdf = trades_df.copy()
            if "datetime" in tdf.columns:
                tdf["datetime"] = pd.to_datetime(tdf["datetime"], errors="coerce")
                tdf = tdf.dropna(subset=["datetime"])
                tdf = tdf[(tdf["datetime"] >= start_date) & (tdf["datetime"] <= end_date)]
            trade_fees = float(pd.to_numeric(tdf["Transaction_Costs"], errors="coerce").fillna(0.0).sum())

        def _fmt_eur(v: float) -> str:
            return f"€{v:,.2f}"

        income_cost_cards = [
            _stat_card("Dividends", _fmt_eur(gross_div), help_text="Gross dividends received in the selected period."),
            _stat_card(
                "Withholding tax",
                _fmt_eur(with_tax),
                value_style={"color": "red" if with_tax < 0 else "var(--text)"},
                help_text="Dividend withholding tax in the selected period (negative reduces returns).",
            ),
            _stat_card("Net dividends", _fmt_eur(net_div), help_text="Dividends + withholding tax in the selected period."),
            _stat_card(
                "Trade fees",
                "N/A" if trade_fees is None else _fmt_eur(-abs(trade_fees)),
                value_style={"color": "red"} if (trade_fees is not None and trade_fees > 0) else None,
                help_text="Sum of transaction costs on BUY/SELL trades in the selected period.",
            ),
            _stat_card(
                "Other costs",
                _fmt_eur(other_costs),
                value_style={"color": "red" if other_costs < 0 else "var(--text)"},
                help_text="Service/connection/custody and other costs in the selected period.",
            ),
            _stat_card(
                "Interest",
                _fmt_eur(interest),
                value_style={"color": "green" if interest > 0 else ("red" if interest < 0 else "var(--text)")},
                help_text="Interest income/expense in the selected period.",
            ),
        ]

        income_cost_grid = html.Div(
            [
                html.H4("Income & Costs (selected period)", style={"textAlign": "center", "marginTop": "22px"}),
                html.Div(income_cost_cards, className="card-grid"),
            ]
        )

    panel = html.Div([primary_grid, income_cost_grid])
    return panel, beta_returns_df, beta, alpha


def generate_yearly_returns_table(
    performance_df: pd.DataFrame,
    funding_cashflow: pd.DataFrame,
    stock_dataframes: Dict[str, pd.DataFrame],
    benchmark_ticker: str,
) -> html.Div:
    """
    Generates a table showing the Time-Weighted Return (TWR) for each calendar year.
    """
    _step("Starting Step 8.6: Generate Yearly Returns Table")
    # 1. Calculate Daily Returns (TWR) for Portfolio
    port_daily_rets = calculate_adjusted_daily_returns(performance_df["Actual_Portfolio_Value"], funding_cashflow)
    if port_daily_rets.empty:
        return html.Div("Not enough portfolio data for yearly returns.")

    # 2. Calculate Daily Returns for Benchmark
    bmk_df = stock_dataframes.get(benchmark_ticker)
    if bmk_df is None:
        return html.Div("Benchmark data not found for yearly table.")

    price_col = pick_price_column(bmk_df)
    bmk_daily_rets = bmk_df[price_col].pct_change().dropna()
    if bmk_daily_rets.empty:
        return html.Div("Not enough benchmark data for yearly returns.")

    # 3. Resample by Year-End ('YE') and Calculate Compounded Return
    port_yearly = port_daily_rets.resample("YE").apply(lambda x: (1 + x).prod() - 1).rename("Portfolio")
    bmk_yearly = bmk_daily_rets.resample("YE").apply(lambda x: (1 + x).prod() - 1).rename("Benchmark")
    yearly_df = pd.concat([port_yearly, bmk_yearly], axis=1)
    if yearly_df.dropna(how="all").empty:
        return html.Div("Not enough data for yearly comparison.")

    # 4. Create HTML Table
    header = [
        html.Thead(
            html.Tr(
                [
                    html.Th("Year"),
                    html.Th("Your Return"),
                    html.Th(f"{benchmark_ticker} Return"),
                    html.Th("Difference (Alpha)"),
                ]
            )
        )
    ]

    rows = []
    # Sort years descending (newest first)
    yearly_df = yearly_df.sort_index(ascending=False)

    for date, row in yearly_df.iterrows():
        year = date.year
        port_ret = row["Portfolio"]
        bmk_ret = row["Benchmark"]
        diff = port_ret - bmk_ret if pd.notna(port_ret) and pd.notna(bmk_ret) else pd.NA

        # Styling logic
        port_style = (
            {"color": "green" if port_ret >= 0 else "red", "fontWeight": "bold"}
            if pd.notna(port_ret)
            else {"color": "var(--muted)"}
        )
        bmk_style = (
            {"color": "green" if bmk_ret >= 0 else "red"} if pd.notna(bmk_ret) else {"color": "var(--muted)"}
        )
        diff_style = (
            {"color": "green" if diff >= 0 else "red"} if pd.notna(diff) else {"color": "var(--muted)"}
        )

        rows.append(
            html.Tr(
                [
                    html.Td(str(year), style={"fontWeight": "bold"}),
                    html.Td("N/A" if pd.isna(port_ret) else f"{port_ret:.2%}", style=port_style),
                    html.Td("N/A" if pd.isna(bmk_ret) else f"{bmk_ret:.2%}", style=bmk_style),
                    html.Td("N/A" if pd.isna(diff) else f"{diff:+.2%}", style=diff_style),
                ]
            )
        )

    table = html.Table(
        header + [html.Tbody(rows)],
        style={
            "width": "80%",
            "margin": "auto",
            "borderCollapse": "collapse",
            "textAlign": "center",
            "border": "1px solid var(--border)",
            "marginTop": "10px",
        },
    )

    return html.Div(
        [html.H3("Annual Performance (Year over Year)", style={"textAlign": "center", "marginTop": "40px"}), table]
    )


def plot_stock_price_with_trades(
    ticker: str,
    stock_dataframes: Dict[str, pd.DataFrame],
    trades_df: pd.DataFrame,
    lookback_years: Optional[int] = None,
    *,
    theme: Optional[str] = None,
) -> go.Figure:
    """Price chart with buy/sell markers from the user's trade history."""
    fig = go.Figure()

    df_prices = stock_dataframes.get(ticker)
    if df_prices is None or df_prices.empty:
        return fig.update_layout(
            title_text=f"{ticker}: no local price data",
            template=_plotly_template(theme),
            title_x=0.5,
        )

    price_col = pick_price_column(df_prices)
    price_series = df_prices[price_col].dropna()
    if lookback_years:
        cutoff = price_series.index.max() - pd.DateOffset(years=lookback_years)
        price_series = price_series[price_series.index >= cutoff]
    is_dark = (theme or "").strip().lower() == "dark"
    price_line_color = "#e4e4e7" if is_dark else "#4f46e5"
    fig.add_trace(
        go.Scatter(
            x=price_series.index,
            y=price_series,
            mode="lines",
            name="Price",
            line=dict(color=price_line_color, width=2),
        )
    )

    tdf = trades_df[trades_df["Ticker"] == ticker].copy()
    if lookback_years and not tdf.empty:
        tdf = tdf[tdf["date"] >= cutoff]
    if not tdf.empty:
        tdf["Exec_Price"] = np.where(tdf["Quantity"] > 0, tdf["Gross_Value"] / tdf["Quantity"], np.nan)
        tdf = tdf.sort_values(by="date")

        buys = tdf[tdf["type"] == "BUY"]
        sells = tdf[tdf["type"] == "SELL"]

        def _hover(row: pd.Series) -> str:
            qty = float(row.get("Quantity") or 0)
            px = float(row.get("Exec_Price") or 0)
            costs = float(row.get("Transaction_Costs") or 0)
            return f"{row.get('type')}<br>Qty: {qty:,.2f}<br>Exec px: €{px:,.2f}<br>Costs: €{costs:,.2f}"

        if not buys.empty:
            fig.add_trace(
                go.Scatter(
                    x=buys["date"],
                    y=buys["Exec_Price"],
                    mode="markers",
                    name="Buys",
                    marker=dict(color="seagreen", size=10, symbol="triangle-up"),
                    text=[_hover(r) for _, r in buys.iterrows()],
                    hovertemplate="%{text}<extra></extra>",
                )
            )
        if not sells.empty:
            fig.add_trace(
                go.Scatter(
                    x=sells["date"],
                    y=sells["Exec_Price"],
                    mode="markers",
                    name="Sells",
                    marker=dict(color="crimson", size=10, symbol="triangle-down"),
                    text=[_hover(r) for _, r in sells.iterrows()],
                    hovertemplate="%{text}<extra></extra>",
                )
            )

    title_suffix = f" (last {lookback_years}y)" if lookback_years else ""
    fig.update_layout(
        title_text=f"{ticker}: price + your trades{title_suffix}",
        title_x=0.5,
        template=_plotly_template(theme),
        xaxis_title="Date",
        yaxis_title=f"Price ({price_col})",
        xaxis_rangeslider_visible=False,
    )
    return fig


def plot_quarterly_earnings(
    fundamentals: Optional[dict],
    ticker: str,
    *,
    lookback_years: Optional[int] = None,
    theme: Optional[str] = None,
) -> go.Figure:
    """Revenue/Earnings chart from cached yfinance fundamentals (annual preferred for longer horizons)."""
    fig = go.Figure()
    if not fundamentals:
        return fig.update_layout(
            title_text=f"{ticker}: fundamentals not cached (run update_fundamentals.py)",
            template=_plotly_template(theme),
            title_x=0.5,
        )

    info = fundamentals.get("info") or {}
    currency = info.get("financialCurrency") or info.get("currency")

    quarterly_records = fundamentals.get("quarterly_earnings") or []
    annual_records = fundamentals.get("annual_income") or []
    prefer_annual = (lookback_years is None) or (int(lookback_years) >= 5)
    use_annual = bool(annual_records) and (prefer_annual or not quarterly_records)

    records = annual_records if use_annual else quarterly_records
    df = pd.DataFrame(records)
    if df.empty or "Date" not in df.columns:
        return fig.update_layout(
            title_text=f"{ticker}: no earnings data",
            template=_plotly_template(theme),
            title_x=0.5,
        )

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date")
    if lookback_years and not df.empty:
        cutoff = df["Date"].max() - pd.DateOffset(years=int(lookback_years))
        df = df[df["Date"] >= cutoff]

    if "Revenue" in df.columns:
        df["Revenue"] = pd.to_numeric(df["Revenue"], errors="coerce")
        fig.add_trace(go.Bar(x=df["Date"], y=df["Revenue"], name="Revenue", marker_color="royalblue", opacity=0.8))

    if "Earnings" in df.columns:
        df["Earnings"] = pd.to_numeric(df["Earnings"], errors="coerce")
        fig.add_trace(go.Bar(x=df["Date"], y=df["Earnings"], name="Earnings", marker_color="seagreen", opacity=0.8))

    title_suffix = f" (last {lookback_years}y)" if lookback_years else ""
    period_label = "annual" if use_annual else "quarterly"
    period_title = "Year" if use_annual else "Quarter"
    fig.update_layout(
        title_text=f"{ticker}: {period_label} revenue & earnings{title_suffix}",
        title_x=0.5,
        template=_plotly_template(theme),
        barmode="group",
        xaxis_title=period_title,
        yaxis_title=f"Value ({currency})" if currency else "Value",
        xaxis_rangeslider_visible=False,
    )
    return fig


def plot_dividends_and_taxes(
    all_cash_events: Optional[pd.DataFrame],
    ticker: str,
    *,
    theme: Optional[str] = None,
) -> go.Figure:
    """Dividend history for a ticker (gross, withholding tax, net)."""
    fig = go.Figure()
    if all_cash_events is None or all_cash_events.empty:
        return fig.update_layout(
            title_text=f"{ticker}: no cashflow data",
            template=_plotly_template(theme),
            title_x=0.5,
        )
    if "Ticker" not in all_cash_events.columns:
        return fig.update_layout(
            title_text=f"{ticker}: no per-ticker dividend data",
            template=_plotly_template(theme),
            title_x=0.5,
        )

    df = all_cash_events.copy()
    df = df[df["Ticker"].astype("string").str.strip() == str(ticker)]
    df = df[df["Type"].isin(["DIVIDEND", "WITHHOLDING_TAX"])].copy()
    if df.empty:
        return fig.update_layout(
            title_text=f"{ticker}: no dividend data",
            template=_plotly_template(theme),
            title_x=0.5,
        )

    df["DateTime"] = pd.to_datetime(df["DateTime"], errors="coerce")
    df = df.dropna(subset=["DateTime"]).sort_values("DateTime").set_index("DateTime")
    df["Cash_Change"] = pd.to_numeric(df["Cash_Change"], errors="coerce")
    df = df.dropna(subset=["Cash_Change"])
    if df.empty:
        return fig.update_layout(
            title_text=f"{ticker}: no dividend data",
            template=_plotly_template(theme),
            title_x=0.5,
        )

    yearly = (
        df.groupby([pd.Grouper(freq="YE"), "Type"])["Cash_Change"]
        .sum()
        .unstack("Type")
        .fillna(0.0)
        .sort_index()
    )
    gross = yearly.get("DIVIDEND", pd.Series(dtype=float))
    tax = yearly.get("WITHHOLDING_TAX", pd.Series(dtype=float))
    net = gross.add(tax, fill_value=0.0)

    fig.add_trace(go.Bar(x=yearly.index, y=gross, name="Gross dividends", marker_color="limegreen", opacity=0.85))
    fig.add_trace(go.Bar(x=yearly.index, y=tax, name="Withholding tax", marker_color="tomato", opacity=0.85))
    fig.add_trace(
        go.Scatter(
            x=yearly.index,
            y=net,
            mode="lines+markers",
            name="Net",
            line=dict(color="gray", width=2),
        )
    )

    fig.update_layout(
        title_text=f"{ticker}: dividends (annual)",
        title_x=0.5,
        template=_plotly_template(theme),
        barmode="relative",
        xaxis_title="Year",
        yaxis_title="Amount (EUR)",
        xaxis_rangeslider_visible=False,
    )
    return fig


def plot_fx_attribution(
    ticker: str,
    stock_dataframes: Dict[str, pd.DataFrame],
    fundamentals: Optional[dict],
    *,
    base_currency: str = "EUR",
    theme: Optional[str] = None,
) -> go.Figure:
    """Decompose returns into asset vs FX for non-base-currency tickers."""
    fig = go.Figure()
    df_prices = stock_dataframes.get(ticker)
    if df_prices is None or df_prices.empty:
        return fig.update_layout(
            title_text=f"{ticker}: no local price data",
            template=_plotly_template(theme),
            title_x=0.5,
        )

    info = (fundamentals or {}).get("info") or {}
    price_ccy = (info.get("currency") or "").upper().strip()
    base_ccy = (base_currency or "EUR").upper().strip()
    if not price_ccy:
        return fig.update_layout(
            title_text=f"{ticker}: FX attribution not available (missing currency)",
            template=_plotly_template(theme),
            title_x=0.5,
        )
    if price_ccy == base_ccy:
        return fig.update_layout(
            title_text=f"{ticker}: FX attribution not applicable ({base_ccy} priced)",
            template=_plotly_template(theme),
            title_x=0.5,
        )

    price_col = pick_price_column(df_prices)
    px_local = df_prices[price_col].dropna()
    if px_local.empty:
        return fig.update_layout(
            title_text=f"{ticker}: FX attribution not available (empty price series)",
            template=_plotly_template(theme),
            title_x=0.5,
        )

    fx_series, fx_label = _get_fx_series(stock_dataframes, base_ccy, price_ccy)
    if fx_series is None or fx_series.empty:
        return fig.update_layout(
            title_text=f"{ticker}: FX attribution not available (missing {base_ccy}{price_ccy}=X)",
            template=_plotly_template(theme),
            title_x=0.5,
        )

    fx = fx_series.reindex(px_local.index, method="ffill").dropna()
    px_local = px_local.reindex(fx.index).dropna()
    if px_local.empty or fx.empty:
        return fig.update_layout(
            title_text=f"{ticker}: FX attribution not available (alignment issue)",
            template=_plotly_template(theme),
            title_x=0.5,
        )

    # fx is (price_ccy per base_ccy). Convert local -> base by dividing.
    px_base = (px_local / fx).replace([np.inf, -np.inf], np.nan).dropna()
    if px_base.empty or px_base.iloc[0] <= 0:
        return fig.update_layout(
            title_text=f"{ticker}: FX attribution not available (bad price data)",
            template=_plotly_template(theme),
            title_x=0.5,
        )

    asset_index = px_local / float(px_local.iloc[0])
    fx_index = (float(fx.iloc[0]) / fx).replace([np.inf, -np.inf], np.nan).dropna()
    total_index = px_base / float(px_base.iloc[0])

    aligned = pd.concat(
        [
            asset_index.rename("Asset (local)"),
            fx_index.rename(f"FX ({fx_label})"),
            total_index.rename(f"Total ({base_ccy})"),
        ],
        axis=1,
        join="inner",
    ).dropna()

    if aligned.empty:
        return fig.update_layout(
            title_text=f"{ticker}: FX attribution not available",
            template=_plotly_template(theme),
            title_x=0.5,
        )

    fig.add_trace(go.Scatter(x=aligned.index, y=aligned["Total (" + base_ccy + ")"], mode="lines", name=f"Unhedged ({base_ccy})"))
    fig.add_trace(go.Scatter(x=aligned.index, y=aligned["Asset (local)"], mode="lines", name="Hedged (asset-only)", line=dict(dash="dot")))
    fig.add_trace(go.Scatter(x=aligned.index, y=aligned[f"FX ({fx_label})"], mode="lines", name="FX component", line=dict(dash="dash")))

    fig.update_layout(
        title_text=f"{ticker}: return attribution ({price_ccy}->{base_ccy} via {fx_label})",
        title_x=0.5,
        template=_plotly_template(theme),
        xaxis_title="Date",
        yaxis_title="Return index (1.0 = start)",
        xaxis_rangeslider_visible=False,
    )
    return fig


def render_portfolio_attribution_content(
    holdings_over_time: pd.DataFrame,
    trades_df: pd.DataFrame,
    all_cash_events: pd.DataFrame,
    stock_dataframes: Dict[str, pd.DataFrame],
    df_stock_info: Optional[pd.DataFrame],
    start_date,
    end_date,
    *,
    base_currency: str = "EUR",
    theme: Optional[str] = None,
) -> html.Div:
    """Attribution breakdown: price vs dividends vs FX vs fees (plus per-ticker and per-sector contributions)."""
    if holdings_over_time is None or holdings_over_time.empty:
        return html.Div("No holdings data available.")

    start = pd.to_datetime(start_date, errors="coerce")
    end = pd.to_datetime(end_date, errors="coerce")
    if pd.isna(start) or pd.isna(end):
        return html.Div("Select a valid date range.")
    start = start.normalize()
    end = end.normalize()
    if start > end:
        start, end = end, start

    extended_start = start - pd.Timedelta(days=1)
    date_index = pd.date_range(start=extended_start, end=end, freq="D")
    if len(date_index) < 2:
        return html.Div("Select a longer date range for attribution.")

    base_ccy = (base_currency or "EUR").upper().strip()

    def _fmt_eur(v: float) -> str:
        try:
            value = float(v)
        except Exception:
            value = 0.0
        sign = "-" if value < 0 else ""
        return f"{sign}€{abs(value):,.2f}"

    # Optional per-ticker metadata overrides via mapping CSV (user-editable).
    currency_overrides: dict[str, str] = {}
    if df_stock_info is not None and not df_stock_info.empty and "Ticker" in df_stock_info.columns:
        meta = df_stock_info.copy()
        meta["Ticker"] = meta["Ticker"].astype("string").fillna("").astype(str).str.strip()
        if "Currency" in meta.columns:
            c = meta["Currency"].astype("string").fillna("").astype(str).str.strip().replace("", pd.NA).dropna()
            currency_overrides = dict(zip(meta.loc[c.index, "Ticker"], c.tolist()))

    fundamentals_cache: dict[str, Optional[dict]] = {}

    def _fundamentals(ticker: str) -> Optional[dict]:
        if ticker not in fundamentals_cache:
            fundamentals_cache[ticker] = load_cached_fundamentals(ticker)
        return fundamentals_cache[ticker]

    def _resolve_currency(ticker: str) -> Optional[str]:
        if ticker in currency_overrides:
            return str(currency_overrides[ticker]).upper().strip()
        info = (_fundamentals(ticker) or {}).get("info") or {}
        ccy = info.get("currency")
        if not ccy:
            return None
        return str(ccy).upper().strip()

    # Cash events (income/cost attribution) within the selected period.
    ev = all_cash_events.copy() if all_cash_events is not None else pd.DataFrame()
    if not ev.empty:
        ev["DateTime"] = pd.to_datetime(ev["DateTime"], errors="coerce")
        ev = ev.dropna(subset=["DateTime"])
        ev["Date"] = ev["DateTime"].dt.normalize()
        ev = ev[(ev["Date"] >= start) & (ev["Date"] <= end)].copy()
        ev["Cash_Change"] = pd.to_numeric(ev["Cash_Change"], errors="coerce").fillna(0.0)

    dividends_by_ticker: dict[str, float] = {}
    tax_by_ticker: dict[str, float] = {}
    if not ev.empty and "Ticker" in ev.columns:
        tickers = ev["Ticker"].astype("string").fillna("").astype(str).str.strip()
        m_div = ev["Type"] == "DIVIDEND"
        if m_div.any():
            dividends_by_ticker = (
                ev.loc[m_div]
                .groupby(tickers[m_div])["Cash_Change"]
                .sum()
                .to_dict()
            )
        m_tax = ev["Type"] == "WITHHOLDING_TAX"
        if m_tax.any():
            tax_by_ticker = (
                ev.loc[m_tax]
                .groupby(tickers[m_tax])["Cash_Change"]
                .sum()
                .to_dict()
            )

    other_costs_total = float(ev.loc[ev["Type"] == "COST", "Cash_Change"].sum()) if not ev.empty else 0.0
    interest_total = float(ev.loc[ev["Type"] == "INTEREST", "Cash_Change"].sum()) if not ev.empty else 0.0
    withholding_tax_total = float(sum(tax_by_ticker.values())) if tax_by_ticker else 0.0

    # Trade fees per ticker (transaction costs) within the selected period.
    trade_fees_by_ticker: dict[str, float] = {}
    trade_fees_total = 0.0
    if trades_df is not None and not trades_df.empty and "Transaction_Costs" in trades_df.columns:
        tdf = trades_df.copy()
        if "date" in tdf.columns:
            tdf["date"] = pd.to_datetime(tdf["date"], errors="coerce").dt.normalize()
            tdf = tdf.dropna(subset=["date"])
            tdf = tdf[(tdf["date"] >= start) & (tdf["date"] <= end)]
        fees = pd.to_numeric(tdf["Transaction_Costs"], errors="coerce").fillna(0.0)
        tick = tdf.get("Ticker", pd.Series(dtype="string")).astype("string").fillna("").astype(str).str.strip()
        if not tick.empty:
            trade_fees_by_ticker = fees.groupby(tick).sum().to_dict()
            trade_fees_total = float(fees.sum())
    trade_fees_total_signed = -abs(float(trade_fees_total))

    # Mark-to-market attribution from holdings and prices.
    tickers = [str(t).strip() for t in holdings_over_time.columns.tolist()]
    records = []
    total_price_pnl = 0.0
    total_fx_pnl = 0.0

    for ticker in tickers:
        if not ticker:
            continue

        qty = holdings_over_time.get(ticker, pd.Series(dtype=float)).reindex(date_index).ffill().fillna(0.0)
        qty_prev = qty.shift(1).fillna(0.0)

        price_pnl = 0.0
        fx_pnl = 0.0

        df_prices = stock_dataframes.get(ticker)
        if df_prices is not None and not df_prices.empty:
            try:
                price_col = pick_price_column(df_prices)
            except Exception:
                price_col = None
            if price_col and price_col in df_prices.columns:
                px_local = pd.to_numeric(df_prices[price_col], errors="coerce").reindex(date_index).ffill()
                px_prev = px_local.shift(1)
                delta_px = px_local - px_prev

                ccy = _resolve_currency(ticker)
                if ccy and ccy != base_ccy:
                    fx_series, _ = _get_fx_series(stock_dataframes, base_ccy, ccy)
                    if fx_series is not None and not fx_series.empty:
                        fx = pd.to_numeric(fx_series, errors="coerce").reindex(date_index).ffill()
                        eur_per_ccy = (1.0 / fx).replace([np.inf, -np.inf], np.nan)
                        eur_prev = eur_per_ccy.shift(1)
                        asset_pnl = (qty_prev * delta_px * eur_prev).replace([np.inf, -np.inf], np.nan).fillna(0.0)
                        fx_part = (qty_prev * px_prev * (eur_per_ccy - eur_prev)).replace([np.inf, -np.inf], np.nan).fillna(0.0)
                        price_pnl = float(asset_pnl.loc[start:end].sum())
                        fx_pnl = float(fx_part.loc[start:end].sum())
                    else:
                        asset_pnl = (qty_prev * delta_px).replace([np.inf, -np.inf], np.nan).fillna(0.0)
                        price_pnl = float(asset_pnl.loc[start:end].sum())
                else:
                    asset_pnl = (qty_prev * delta_px).replace([np.inf, -np.inf], np.nan).fillna(0.0)
                    price_pnl = float(asset_pnl.loc[start:end].sum())

        dividends = float(dividends_by_ticker.get(ticker, 0.0))
        withholding_tax = float(tax_by_ticker.get(ticker, 0.0))
        trade_fees = float(trade_fees_by_ticker.get(ticker, 0.0))
        fees = (-abs(trade_fees)) + withholding_tax

        total = price_pnl + fx_pnl + dividends + fees
        if abs(total) < 1e-9 and abs(dividends) < 1e-9 and abs(fees) < 1e-9 and abs(price_pnl) < 1e-9 and abs(fx_pnl) < 1e-9:
            continue

        records.append(
            {
                "Ticker": ticker,
                "Price": price_pnl,
                "FX": fx_pnl,
                "Dividends": dividends,
                "Fees": fees,
                "Total": total,
            }
        )
        total_price_pnl += price_pnl
        total_fx_pnl += fx_pnl

    # Add unallocated account-level costs/interest (not tied to a single ticker).
    unallocated_fees = float(other_costs_total + interest_total)
    if abs(unallocated_fees) > 1e-9:
        records.append(
            {
                "Ticker": "(Unallocated)",
                "Price": 0.0,
                "FX": 0.0,
                "Dividends": 0.0,
                "Fees": unallocated_fees,
                "Total": unallocated_fees,
            }
        )

    if not records:
        return html.Div("No attribution data available for the selected period.")

    df = pd.DataFrame(records).fillna(0.0)

    total_dividends = float(df["Dividends"].sum())
    total_fees = float(df["Fees"].sum())
    total_pnl = float(df["Total"].sum())

    # --- Figures ---
    components = ["Price", "FX", "Dividends", "Fees & taxes"]
    values = [float(total_price_pnl), float(total_fx_pnl), float(total_dividends), float(total_fees)]
    bar_colors = ["seagreen" if v >= 0 else "crimson" for v in values]

    fig = go.Figure(
        go.Bar(
            x=components,
            y=values,
            marker_color=bar_colors,
            text=[_fmt_eur(v) for v in values],
            textposition="auto",
            hovertemplate="%{x}: %{y:,.2f} €<extra></extra>",
        )
    )
    fig.update_layout(
        title_text=f"Where your P&L came from (selected period) — Total: {_fmt_eur(total_pnl)}",
        title_x=0.5,
        template=_plotly_template(theme),
        yaxis_title="P&L (EUR)",
        xaxis_title="Component",
    )
    fig.add_hline(y=0, line_width=1, line_color="rgba(148, 163, 184, 0.55)")

    # --- KPI cards ---
    pnl_style = {"color": "green" if total_pnl >= 0 else "red"}
    cards = html.Div(
        [
            _stat_card("Total P&L", _fmt_eur(total_pnl), value_style=pnl_style),
            _stat_card("Price", _fmt_eur(total_price_pnl), value_style={"color": "green" if total_price_pnl >= 0 else "red"}),
            _stat_card("FX", _fmt_eur(total_fx_pnl), value_style={"color": "green" if total_fx_pnl >= 0 else "red"}),
            _stat_card("Dividends", _fmt_eur(total_dividends), value_style={"color": "green" if total_dividends >= 0 else "red"}),
            _stat_card(
                "Fees & taxes",
                _fmt_eur(total_fees),
                value_style={"color": "red" if total_fees < 0 else "green"},
                help_text="Includes trade transaction costs, dividend withholding tax, and unallocated account costs/interest.",
            ),
        ],
        className="card-grid",
        style={"marginTop": "8px"},
    )

    # --- Per-ticker table (top 25 by absolute impact) ---
    df["AbsTotal"] = df["Total"].abs()
    top_df = df.sort_values("AbsTotal", ascending=False).head(25).drop(columns=["AbsTotal"])

    header_cell = {"textAlign": "left", "padding": "10px 12px"}
    header_cell_right = {**header_cell, "textAlign": "right"}
    cell_base = {
        "borderBottom": "1px solid var(--border)",
        "padding": "10px 12px",
        "fontVariantNumeric": "tabular-nums",
    }
    cell_left = {**cell_base, "textAlign": "left"}
    cell_right = {**cell_base, "textAlign": "right"}
    link_style = {"color": "var(--text)", "textDecoration": "none", "fontWeight": "600"}

    table_header = [
        html.Thead(
            html.Tr(
                [
                    html.Th("Ticker", style=header_cell),
                    html.Th("Total", style=header_cell_right),
                    html.Th("Price", style=header_cell_right),
                    html.Th("FX", style=header_cell_right),
                    html.Th("Dividends", style=header_cell_right),
                    html.Th("Fees", style=header_cell_right),
                ]
            )
        )
    ]

    table_rows = []
    for idx, row in enumerate(top_df.to_dict(orient="records")):
        row_style = {"backgroundColor": "var(--surface-2)" if idx % 2 else "var(--surface)"}
        ticker = str(row["Ticker"])
        ticker_cell = ticker
        if not ticker.startswith("("):
            ticker_cell = dcc.Link(ticker, href=_detail_href(ticker), style=link_style)
        total_val = float(row["Total"])
        total_style = {"color": "green" if total_val >= 0 else "red", "fontWeight": "600"}
        table_rows.append(
            html.Tr(
                [
                    html.Td(ticker_cell, style=cell_left),
                    html.Td(_fmt_eur(total_val), style={**cell_right, **total_style}),
                    html.Td(_fmt_eur(float(row["Price"])), style=cell_right),
                    html.Td(_fmt_eur(float(row["FX"])), style=cell_right),
                    html.Td(_fmt_eur(float(row["Dividends"])), style=cell_right),
                    html.Td(_fmt_eur(float(row["Fees"])), style=cell_right),
                ],
                style=row_style,
            )
        )

    table = html.Table(
        table_header + [html.Tbody(table_rows)],
        style={
            "width": "95%",
            "margin": "auto",
            "borderCollapse": "collapse",
            "border": "1px solid var(--border)",
        },
    )

    return html.Div(
        [
            cards,
            html.P(
                [
                    html.Strong("How to read: "),
                    "each bar is a component of your total P&L for the selected period.",
                ],
                style={"textAlign": "center", "color": "var(--muted)", "marginTop": "10px"},
            ),
            html.Div(
                [
                    html.H4("Fees & taxes breakdown (selected period)", style={"textAlign": "center", "marginTop": "18px"}),
                    html.Div(
                        [
                            _stat_card("Trade fees", _fmt_eur(trade_fees_total_signed), value_style={"color": "red"}),
                            _stat_card(
                                "Withholding tax",
                                _fmt_eur(withholding_tax_total),
                                value_style={"color": "red" if withholding_tax_total < 0 else "green"},
                            ),
                            _stat_card(
                                "Other account costs",
                                _fmt_eur(other_costs_total),
                                value_style={"color": "red" if other_costs_total < 0 else "green"},
                            ),
                            _stat_card(
                                "Interest",
                                _fmt_eur(interest_total),
                                value_style={"color": "green" if interest_total > 0 else ("red" if interest_total < 0 else "var(--text)")},
                            ),
                        ],
                        className="card-grid",
                    ),
                    html.P(
                        "Note: Trade fees come from DeGiro transaction costs (allocated per-trade). Other costs/interest are account-level and shown as (Unallocated) in the table.",
                        style={"textAlign": "center", "color": "var(--muted)", "marginTop": "8px"},
                    ),
                ]
            ),
            dcc.Graph(figure=fig, className="dash-graph"),
            html.H4("Top contributors (tickers)", style={"textAlign": "center", "marginTop": "22px"}),
            table,
            html.P(
                "Tip: add an optional 'Currency' column to your ticker mapping CSV to improve FX attribution.",
                style={"textAlign": "center", "color": "var(--muted)", "marginTop": "10px"},
            ),
        ],
        style={"width": "100%"},
    )


def render_dividend_kpis(
    trades_df: pd.DataFrame,
    holdings_over_time: Optional[pd.DataFrame],
    all_cash_events: Optional[pd.DataFrame],
    ticker: str,
) -> html.Div:
    """KPI cards for dividends, withholding tax, and yield on cost."""
    if all_cash_events is None or all_cash_events.empty or "Ticker" not in all_cash_events.columns:
        return html.Div()

    df = all_cash_events.copy()
    df = df[df["Ticker"].astype("string").str.strip() == str(ticker)]
    df = df[df["Type"].isin(["DIVIDEND", "WITHHOLDING_TAX"])].copy()
    if df.empty:
        return html.Div()

    df["DateTime"] = pd.to_datetime(df["DateTime"], errors="coerce")
    df = df.dropna(subset=["DateTime"]).sort_values("DateTime")
    df["Cash_Change"] = pd.to_numeric(df["Cash_Change"], errors="coerce")
    df = df.dropna(subset=["Cash_Change"])
    if df.empty:
        return html.Div()

    end = df["DateTime"].max().normalize()
    start = end - pd.DateOffset(years=1)
    prev_start = start - pd.DateOffset(years=1)
    prev_end = start

    def _sum_window(start_dt: pd.Timestamp, end_dt: pd.Timestamp) -> Tuple[float, float]:
        window = df[(df["DateTime"] >= start_dt) & (df["DateTime"] <= end_dt)]
        gross = float(window.loc[window["Type"] == "DIVIDEND", "Cash_Change"].sum())
        tax = float(window.loc[window["Type"] == "WITHHOLDING_TAX", "Cash_Change"].sum())
        return gross, tax

    gross_12m, tax_12m = _sum_window(start, end)
    net_12m = gross_12m + tax_12m
    gross_prev, tax_prev = _sum_window(prev_start, prev_end)
    net_prev = gross_prev + tax_prev

    growth = None
    if net_prev > 0:
        growth = net_12m / net_prev - 1.0

    qty = 0.0
    if holdings_over_time is not None and not holdings_over_time.empty and str(ticker) in holdings_over_time.columns:
        try:
            qty = float(holdings_over_time[str(ticker)].iloc[-1])
        except Exception:
            qty = 0.0

    avg_buy = calculate_average_buy_prices(trades_df).get(str(ticker))
    cost_basis = None
    if qty > 0 and avg_buy is not None and pd.notna(avg_buy):
        cost_basis = float(avg_buy) * qty

    yoc = None
    if cost_basis is not None and cost_basis > 0:
        yoc = net_12m / cost_basis

    def _fmt_eur(v: float) -> str:
        return f"€{v:,.2f}"

    def _fmt_pct(v: Optional[float]) -> str:
        if v is None or pd.isna(v):
            return "N/A"
        return f"{float(v):.2%}"

    cards = [
        _stat_card("Dividends (12M)", _fmt_eur(gross_12m), help_text="Sum of gross dividend payments over the last 12 months."),
        _stat_card(
            "Withholding tax (12M)",
            _fmt_eur(tax_12m),
            value_style={"color": "red" if tax_12m < 0 else "var(--text)"},
            help_text="Dividend withholding tax over the last 12 months (negative reduces returns).",
        ),
        _stat_card("Net dividends (12M)", _fmt_eur(net_12m), help_text="Gross dividends + withholding tax over the last 12 months."),
        _stat_card(
            "Dividend growth (12M)",
            _fmt_pct(growth),
            help_text="Net dividends over the last 12 months vs the prior 12 months.",
        ),
        _stat_card(
            "Yield on cost (12M)",
            _fmt_pct(yoc),
            help_text="Net dividends (12M) divided by your current cost basis (approx.).",
        ),
    ]
    return html.Div(cards, className="card-grid", style={"marginTop": "16px"})


def plot_quarterly_growth(fundamentals: Optional[dict], ticker: str, *, theme: Optional[str] = None) -> go.Figure:
    """YoY growth for revenue/earnings (quarterly)."""
    fig = go.Figure()
    if not fundamentals:
        return fig.update_layout(
            title_text=f"{ticker}: fundamentals not cached (run update_fundamentals.py)",
            template=_plotly_template(theme),
            title_x=0.5,
        )

    records = fundamentals.get("quarterly_earnings") or []
    qdf = pd.DataFrame(records)
    if qdf.empty or "Date" not in qdf.columns:
        return fig.update_layout(
            title_text=f"{ticker}: no quarterly earnings data",
            template=_plotly_template(theme),
            title_x=0.5,
        )

    qdf["Date"] = pd.to_datetime(qdf["Date"], errors="coerce")
    qdf = qdf.dropna(subset=["Date"]).sort_values("Date").set_index("Date")

    if "Revenue" in qdf.columns:
        qdf["Revenue"] = pd.to_numeric(qdf["Revenue"], errors="coerce")
        qdf["Revenue_YoY"] = qdf["Revenue"] / qdf["Revenue"].shift(4) - 1
        fig.add_trace(go.Scatter(x=qdf.index, y=qdf["Revenue_YoY"], mode="lines+markers", name="Revenue YoY"))

    if "Earnings" in qdf.columns:
        qdf["Earnings"] = pd.to_numeric(qdf["Earnings"], errors="coerce")
        qdf["Earnings_YoY"] = qdf["Earnings"] / qdf["Earnings"].shift(4) - 1
        fig.add_trace(go.Scatter(x=qdf.index, y=qdf["Earnings_YoY"], mode="lines+markers", name="Earnings YoY"))

    fig.update_layout(
        title_text=f"{ticker}: quarterly YoY growth",
        title_x=0.5,
        template=_plotly_template(theme),
        xaxis_title="Quarter",
        yaxis_title="Growth",
        yaxis_tickformat=".0%",
        xaxis_rangeslider_visible=False,
    )
    return fig


def render_quarterly_growth_table(
    fundamentals: Optional[dict],
    ticker: str,
    *,
    lookback_years: Optional[int] = None,
) -> html.Div:
    """Table of revenue/earnings and YoY growth (annual preferred for longer horizons)."""
    if not fundamentals:
        return html.Div(
            [
                html.H4(f"{ticker}: earnings growth", style={"textAlign": "center"}),
                html.P("No fundamentals cache found. Run `python update_fundamentals.py`."),
            ],
            style={"width": "95%", "margin": "auto"},
        )

    info = fundamentals.get("info") or {}
    currency = info.get("financialCurrency") or info.get("currency")

    quarterly_records = fundamentals.get("quarterly_earnings") or []
    annual_records = fundamentals.get("annual_income") or []
    prefer_annual = (lookback_years is None) or (int(lookback_years) >= 5)
    use_annual = bool(annual_records) and (prefer_annual or not quarterly_records)

    records = annual_records if use_annual else quarterly_records
    df = pd.DataFrame(records)
    if df.empty or "Date" not in df.columns:
        return html.Div(
            [
                html.H4(f"{ticker}: earnings growth", style={"textAlign": "center"}),
                html.P("No earnings data available."),
            ],
            style={"width": "95%", "margin": "auto"},
        )

    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date").set_index("Date")
    if df.empty:
        return html.Div(
            [
                html.H4(f"{ticker}: earnings growth", style={"textAlign": "center"}),
                html.P("No earnings data available."),
            ],
            style={"width": "95%", "margin": "auto"},
        )

    shift_periods = 1 if use_annual else 4
    for col in ("Revenue", "Earnings"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            prev = df[col].shift(shift_periods)
            df[f"{col}_YoY"] = np.where(prev > 0, (df[col] / prev) - 1, np.nan)
        else:
            df[f"{col}_YoY"] = np.nan

    if lookback_years and not df.empty:
        cutoff = df.index.max() - pd.DateOffset(years=int(lookback_years))
        df = df[df.index >= cutoff]

    def _fmt_pct(value: Optional[float]) -> str:
        if value is None or pd.isna(value):
            return "N/A"
        return f"{float(value):.2%}"

    def _fmt_value(value: Optional[float]) -> str:
        if value is None or pd.isna(value):
            return "N/A"
        try:
            value = float(value)
        except Exception:
            return "N/A"
        mag = abs(value)
        if mag >= 1e12:
            return f"{value / 1e12:.2f}T"
        if mag >= 1e9:
            return f"{value / 1e9:.2f}B"
        if mag >= 1e6:
            return f"{value / 1e6:.2f}M"
        if mag >= 1e3:
            return f"{value / 1e3:.2f}K"
        return f"{value:,.0f}"

    def _pct_style(value: Optional[float]) -> dict:
        if value is None or pd.isna(value):
            return {}
        return {"color": "green" if value >= 0 else "red", "fontWeight": "bold"}

    period_label = "Year" if use_annual else "Quarter"
    header = [
        html.Thead(
            html.Tr(
                [
                    html.Th(period_label),
                    html.Th(f"Revenue ({currency})" if currency else "Revenue"),
                    html.Th("Revenue YoY"),
                    html.Th(f"Earnings ({currency})" if currency else "Earnings"),
                    html.Th("Earnings YoY"),
                ]
            )
        )
    ]

    rows = []
    for _, row in df.reset_index().sort_values("Date", ascending=False).iterrows():
        rev_yoy = row.get("Revenue_YoY")
        earn_yoy = row.get("Earnings_YoY")
        rows.append(
            html.Tr(
                [
                    html.Td(row["Date"].strftime("%Y-%m-%d")),
                    html.Td(_fmt_value(row.get("Revenue"))),
                    html.Td(_fmt_pct(rev_yoy), style=_pct_style(rev_yoy)),
                    html.Td(_fmt_value(row.get("Earnings"))),
                    html.Td(_fmt_pct(earn_yoy), style=_pct_style(earn_yoy)),
                ]
            )
        )

    table = html.Table(
        header + [html.Tbody(rows)],
        style={
            "width": "80%",
            "margin": "auto",
            "borderCollapse": "collapse",
            "textAlign": "center",
            "border": "1px solid var(--border)",
        },
    )

    return html.Div(
        [
            html.H4(
                f"{ticker}: {'annual' if use_annual else 'quarterly'} revenue/earnings",
                style={"textAlign": "center", "marginTop": "20px"},
            ),
            html.P(
                "YoY compares fiscal years." if use_annual else "YoY compares the same quarter vs last year.",
                style={"textAlign": "center", "color": "var(--muted)"},
            ),
            table,
        ],
        style={"width": "95%", "margin": "auto"},
    )


def plot_pe_ratio(
    ticker: str,
    stock_dataframes: Dict[str, pd.DataFrame],
    fundamentals: Optional[dict],
    *,
    lookback_years: Optional[int] = None,
    theme: Optional[str] = None,
) -> go.Figure:
    """Approximate P/E over time using cached earnings + shares."""
    fig = go.Figure()
    df_prices = stock_dataframes.get(ticker)
    if df_prices is None or df_prices.empty:
        return fig.update_layout(
            title_text=f"{ticker}: no local price data",
            template=_plotly_template(theme),
            title_x=0.5,
        )

    price_col = pick_price_column(df_prices)
    price_series = df_prices[price_col].dropna()
    if lookback_years and not price_series.empty:
        cutoff = price_series.index.max() - pd.DateOffset(years=int(lookback_years))
        price_series = price_series[price_series.index >= cutoff]

    if fundamentals:
        info = fundamentals.get("info") or {}
        price_currency = info.get("currency")
        financial_currency = info.get("financialCurrency")
        price_series_for_pe = price_series
        title_suffix = ""
        fx_daily = None
        fx_label = None
        if price_currency and financial_currency and price_currency != financial_currency:
            fx_series, fx_label = _get_fx_series(stock_dataframes, price_currency, financial_currency)
            if fx_series is not None and not fx_series.empty:
                fx_daily = fx_series.reindex(price_series.index, method="ffill")
                price_series_for_pe = (price_series * fx_daily).dropna()
                if price_series_for_pe.empty:
                    fx_series = None
            if fx_series is None or fx_series.empty:
                trailing_pe = info.get("trailingPE")
                if trailing_pe is not None and np.isfinite(trailing_pe) and float(trailing_pe) > 0:
                    pe_const = pd.Series(float(trailing_pe), index=price_series.index)
                    fig.add_trace(go.Scatter(x=pe_const.index, y=pe_const, mode="lines", name="Trailing P/E"))
                    return fig.update_layout(
                        title_text=(
                            f"{ticker}: P/E (trailing snapshot, currency mismatch "
                            f"{price_currency}/{financial_currency}; add FX data)"
                        ),
                        title_x=0.5,
                        template=_plotly_template(theme),
                        xaxis_title="Date",
                        yaxis_title="P/E",
                        xaxis_rangeslider_visible=False,
                    )
                return fig.update_layout(
                    title_text=f"{ticker}: P/E not available (currency mismatch {price_currency}/{financial_currency})",
                    template=_plotly_template(theme),
                    title_x=0.5,
                )
            title_suffix = f" (price converted {price_currency}->{financial_currency} via {fx_label})"

        shares_outstanding = info.get("sharesOutstanding")
        market_cap = info.get("marketCap")
        implied_shares = None
        market_cap_value = None
        if market_cap is not None and not price_series_for_pe.empty:
            try:
                market_cap_value = float(market_cap)
            except (TypeError, ValueError):
                market_cap_value = None
            if market_cap_value is not None:
                if fx_daily is not None and not fx_daily.empty and price_currency and financial_currency:
                    if price_currency != financial_currency:
                        market_cap_value = market_cap_value * float(fx_daily.iloc[-1])
                latest_price = float(price_series_for_pe.iloc[-1])
                if latest_price > 0:
                    implied_shares = market_cap_value / latest_price

        shares_outstanding_value = None
        if shares_outstanding is not None:
            try:
                shares_outstanding_value = float(shares_outstanding)
            except (TypeError, ValueError):
                shares_outstanding_value = None

        shares_used = None
        shares_source = None
        if implied_shares and shares_outstanding_value:
            diff = abs(shares_outstanding_value - implied_shares) / implied_shares
            if diff <= 0.3:
                shares_used = shares_outstanding_value
                shares_source = "sharesOutstanding"
            else:
                shares_used = implied_shares
                shares_source = "implied from marketCap"
        elif shares_outstanding_value:
            shares_used = shares_outstanding_value
            shares_source = "sharesOutstanding"
        elif implied_shares:
            shares_used = implied_shares
            shares_source = "implied from marketCap"

        shares_note = ""
        if shares_source and shares_source != "sharesOutstanding":
            shares_note = f" ({shares_source})"

        records = fundamentals.get("quarterly_earnings") or []
        qdf = pd.DataFrame()
        if records:
            qdf_raw = pd.DataFrame(records)
            if shares_used and not qdf_raw.empty and "Date" in qdf_raw.columns and "Earnings" in qdf_raw.columns:
                qdf_raw["Date"] = pd.to_datetime(qdf_raw["Date"], errors="coerce")
                qdf_raw["Earnings"] = pd.to_numeric(qdf_raw["Earnings"], errors="coerce")
                qdf = qdf_raw.dropna(subset=["Date", "Earnings"]).sort_values("Date").set_index("Date")

        annual_records = fundamentals.get("annual_income") or []
        adf = pd.DataFrame(annual_records)

        eps_daily_annual = None
        if shares_used and not adf.empty and "Date" in adf.columns and "Earnings" in adf.columns:
            adf["Date"] = pd.to_datetime(adf["Date"], errors="coerce")
            adf["Earnings"] = pd.to_numeric(adf["Earnings"], errors="coerce")
            adf = adf.dropna(subset=["Date", "Earnings"]).sort_values("Date").set_index("Date")
            eps_annual = adf["Earnings"] / float(shares_used)
            eps_annual = eps_annual[eps_annual > 0]
            if not eps_annual.empty:
                eps_daily_annual = eps_annual.reindex(price_series_for_pe.index, method="ffill")

        eps_daily_ttm = None
        if shares_used and not qdf.empty and "Earnings" in qdf.columns:
            qdf = qdf.copy()
            qdf.index = pd.to_datetime(qdf.index, errors="coerce")
            eps_ttm = qdf["Earnings"].rolling(4).sum() / float(shares_used)
            eps_ttm = eps_ttm[eps_ttm > 0]
            if not eps_ttm.empty:
                eps_daily_ttm = eps_ttm.reindex(price_series_for_pe.index, method="ffill")

        eps_daily = None
        if eps_daily_ttm is not None and eps_daily_annual is not None:
            eps_daily = eps_daily_ttm.combine_first(eps_daily_annual)
        elif eps_daily_ttm is not None:
            eps_daily = eps_daily_ttm
        elif eps_daily_annual is not None:
            eps_daily = eps_daily_annual

        if eps_daily is not None and not eps_daily.empty:
            pe = (price_series_for_pe / eps_daily).replace([np.inf, -np.inf], np.nan).dropna()
            if not pe.empty:
                mismatch_note = ""
                trailing_pe = info.get("trailingPE")
                if trailing_pe is not None and np.isfinite(trailing_pe) and float(trailing_pe) > 0:
                    latest_pe = float(pe.iloc[-1])
                    if abs(latest_pe - float(trailing_pe)) / float(trailing_pe) > 0.5:
                        pe_const = pd.Series(float(trailing_pe), index=price_series.index)
                        fig.add_trace(
                            go.Scatter(
                                x=pe_const.index,
                                y=pe_const,
                                mode="lines",
                                name="Trailing P/E",
                                line=dict(color="steelblue", dash="dot"),
                            )
                        )
                        mismatch_note = " (EPS mismatch vs trailing P/E)"

                fig.add_trace(
                    go.Scatter(x=pe.index, y=pe, mode="lines", name="P/E (approx)", line=dict(color="darkorange"))
                )
                return fig.update_layout(
                    title_text=f"{ticker}: P/E ratio (approx){title_suffix}{mismatch_note}{shares_note}",
                    title_x=0.5,
                    template=_plotly_template(theme),
                    xaxis_title="Date",
                    yaxis_title="P/E",
                    xaxis_rangeslider_visible=False,
                )

        trailing_pe = info.get("trailingPE")
        if trailing_pe is not None and np.isfinite(trailing_pe) and float(trailing_pe) > 0:
            pe_const = pd.Series(float(trailing_pe), index=price_series.index)
            fig.add_trace(go.Scatter(x=pe_const.index, y=pe_const, mode="lines", name="Trailing P/E"))
            return fig.update_layout(
                title_text=f"{ticker}: P/E ratio (trailing, snapshot)",
                title_x=0.5,
                template=_plotly_template(theme),
                xaxis_title="Date",
                yaxis_title="P/E",
                xaxis_rangeslider_visible=False,
            )

    return fig.update_layout(
        title_text=f"{ticker}: P/E not available (cache missing or insufficient data)",
        template=_plotly_template(theme),
        title_x=0.5,
    )


def render_fundamentals_summary(fundamentals: Optional[dict], ticker: str) -> html.Div:
    if not fundamentals:
        return html.Div(
            [
                html.H4(f"{ticker}: fundamentals"),
                html.P("No fundamentals cache found. Run `python update_fundamentals.py` (requires yfinance)."),
            ],
            style={"width": "95%", "margin": "auto"},
        )

    info = fundamentals.get("info") or {}
    fetched_at = fundamentals.get("fetched_at", "unknown")

    def has_value(v) -> bool:
        if v is None:
            return False
        if isinstance(v, str):
            return v.strip() != "" and v.strip().lower() not in {"n/a", "na", "nan", "none"}
        try:
            return bool(np.isfinite(float(v)))
        except Exception:
            return True

    def fmt_pct(v):
        if v is None:
            return "N/A"
        try:
            return f"{float(v) * 100:.2f}%"
        except Exception:
            return "N/A"

    def fmt_num(v):
        if v is None:
            return "N/A"
        try:
            return f"{float(v):,.2f}"
        except Exception:
            return str(v)

    rows = [
        ("Name", info.get("shortName") or info.get("longName") or ticker),
        ("Sector", info.get("sector")),
        ("Industry", info.get("industry")),
        ("Market Cap", info.get("marketCap")),
        ("Trailing P/E", info.get("trailingPE")),
        ("Forward P/E", info.get("forwardPE")),
        ("Price/Book", info.get("priceToBook")),
        ("Dividend Yield", info.get("dividendYield")),
        ("Revenue Growth", info.get("revenueGrowth")),
        ("Earnings Growth", info.get("earningsGrowth")),
        ("Profit Margin", info.get("profitMargins")),
        ("Operating Margin", info.get("operatingMargins")),
        ("ROE", info.get("returnOnEquity")),
        ("Debt/Equity", info.get("debtToEquity")),
        ("Beta", info.get("beta")),
    ]

    table_rows = []
    filtered_rows = [("Name", rows[0][1])] + [(label, value) for label, value in rows[1:] if has_value(value)]
    if len(filtered_rows) <= 1:
        return html.Div()

    for label, value in filtered_rows:
        if label in ("Revenue Growth", "Earnings Growth", "Profit Margin", "Operating Margin", "ROE", "Dividend Yield"):
            display = fmt_pct(value)
        elif label in ("Name", "Sector", "Industry"):
            display = str(value)
        elif label == "Market Cap":
            display = fmt_num(value) if value is not None else "N/A"
        else:
            display = fmt_num(value)
        table_rows.append(html.Tr([html.Td(label, style={"fontWeight": "bold"}), html.Td(display)]))

    return html.Div(
        [
            html.H4(f"{ticker}: fundamentals", style={"textAlign": "center"}),
            html.P(f"Cached at: {fetched_at}", style={"textAlign": "center", "color": "var(--muted)"}),
            html.Table(
                [html.Tbody(table_rows)],
                style={
                    "width": "95%",
                    "margin": "auto",
                    "borderCollapse": "collapse",
                    "border": "1px solid var(--border)",
                },
            ),
        ],
        style={"width": "95%", "margin": "auto"},
    )


def render_trade_history_table(trades_df: pd.DataFrame, ticker: str) -> html.Div:
    tdf = trades_df[trades_df["Ticker"] == ticker].copy()
    if tdf.empty:
        return html.Div([html.H4("Trade history"), html.P("No trades found for this ticker.")], style={"width": "95%", "margin": "auto"})

    tdf = tdf.sort_values(by="datetime" if "datetime" in tdf.columns else "date")
    tdf["Exec_Price"] = np.where(tdf["Quantity"] > 0, tdf["Gross_Value"] / tdf["Quantity"], np.nan)

    header = [
        html.Thead(
            html.Tr(
                [
                    html.Th("Date"),
                    html.Th("Type"),
                    html.Th("Quantity"),
                    html.Th("Exec Price"),
                    html.Th("Gross Value"),
                    html.Th("Costs"),
                ]
            )
        )
    ]

    rows = []
    for _, row in tdf.iterrows():
        rows.append(
            html.Tr(
                [
                    html.Td(pd.to_datetime(row["date"]).strftime("%Y-%m-%d") if "date" in row else ""),
                    html.Td(row.get("type", "")),
                    html.Td(f"{float(row.get('Quantity') or 0):,.2f}"),
                    html.Td(f"€{float(row.get('Exec_Price') or 0):,.2f}" if pd.notna(row.get("Exec_Price")) else "N/A"),
                    html.Td(f"€{float(row.get('Gross_Value') or 0):,.2f}"),
                    html.Td(f"€{float(row.get('Transaction_Costs') or 0):,.2f}"),
                ]
            )
        )

    table = html.Table(
        header + [html.Tbody(rows)],
        style={"width": "95%", "margin": "auto", "borderCollapse": "collapse", "border": "1px solid var(--border)"},
    )

    return html.Div([html.H4("Trade history", style={"textAlign": "center"}), table], style={"width": "95%", "margin": "auto"})
