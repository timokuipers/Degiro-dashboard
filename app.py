import warnings

import dash
import pandas as pd

try:
    from dash import dcc, html
    from dash.dependencies import Input, Output, State
except ImportError:
    import dash_core_components as dcc
    import dash_html_components as html
    from dash.dependencies import Input, Output, State

import os
import sys
from urllib.parse import parse_qs

try:
    from config_local import (
        BENCHMARK_OPTIONS,
        DASH_PORT,
        DATA_FOLDER,
        DEFAULT_BENCHMARK,
        STOCK_INFO_FILE_PATH,
        TRANSACTIONS_FILE_PATH,
    )
except ImportError:
    from config import (
        BENCHMARK_OPTIONS,
        DASH_PORT,
        DATA_FOLDER,
        DEFAULT_BENCHMARK,
        STOCK_INFO_FILE_PATH,
        TRANSACTIONS_FILE_PATH,
    )

from pipeline import (
    compute_portfolio_and_benchmark_values,
    apply_split_adjustments,
    load_and_clean_transactions,
    load_stock_data,
    map_products_to_tickers,
    process_all_transactions,
    reconstruct_holdings,
)
from fundamentals import load_cached_fundamentals
from helpers import _fatal
from visuals import (
    analyze_volatility_drivers,
    generate_beta_scatter_plot,
    generate_holdings_content,
    generate_performance_summary_panel,
    generate_yearly_returns_table,
    plot_dividends_and_taxes,
    plot_fx_attribution,
    plot_pe_ratio,
    plot_cash_flow_statement,
    plot_performance_summary,
    plot_quarterly_earnings,
    plot_stock_price_with_trades,
    render_portfolio_attribution_content,
    render_dividend_kpis,
    render_fundamentals_summary,
    render_quarterly_growth_table,
    render_trade_history_table,
)

# --- Suppress deprecation warnings for cleaner output ---
warnings.filterwarnings("ignore", category=DeprecationWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

# Env var overrides (optional)
TRANSACTIONS_FILE_PATH = os.getenv("DEGIRO_TRANSACTIONS_FILE", TRANSACTIONS_FILE_PATH)
STOCK_INFO_FILE_PATH = os.getenv("DEGIRO_STOCK_INFO_FILE", STOCK_INFO_FILE_PATH)
DATA_FOLDER = os.getenv("DEGIRO_DATA_FOLDER", DATA_FOLDER)
DASH_PORT = int(os.getenv("DEGIRO_DASH_PORT", str(DASH_PORT)))


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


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


def _find_missing_price_files(ticker_list, data_folder: str):
    missing = []
    for ticker_symbol in _normalize_tickers(ticker_list):
        safe_filename = f"{ticker_symbol.replace('.', '_')}.csv"
        file_path = os.path.join(data_folder, safe_filename)
        if not os.path.exists(file_path):
            missing.append(ticker_symbol)
    return missing


def _resolve_benchmark(preferred: str, stock_dataframes: dict):
    if preferred in stock_dataframes:
        return preferred, None
    available = [b for b in BENCHMARK_OPTIONS if b in stock_dataframes]
    if not available:
        available = sorted(stock_dataframes.keys())
    if available:
        fallback = available[0]
        note = f"Benchmark '{preferred}' is missing. Using '{fallback}' instead."
        return fallback, note
    return None, "No benchmark data available."


def _normalize_theme(value) -> str:
    if value and str(value).strip().lower() == "dark":
        return "dark"
    return "light"


def _has_plot_traces(fig) -> bool:
    if fig is None:
        return False
    try:
        if isinstance(fig, dict):
            data = fig.get("data") or []
            return len(data) > 0
        data = getattr(fig, "data", None) or []
        return len(data) > 0
    except Exception:
        return True


def _hide_if_empty(fig) -> dict:
    return {} if _has_plot_traces(fig) else {"display": "none"}


def run_once_data_pipeline():
    """Executes the heavy data processing pipeline once at startup."""
    print("=" * 50)
    print("--- RUNNING INITIAL DATA PIPELINE (ONCE) ---")
    print("=" * 50)

    tx_raw = load_and_clean_transactions(TRANSACTIONS_FILE_PATH)
    prompt_tickers = _env_flag("DEGIRO_PROMPT_TICKERS", default=sys.stdin.isatty())
    df_stock_info = map_products_to_tickers(tx_raw, STOCK_INFO_FILE_PATH, interactive=prompt_tickers)
    trades_df, funding_cashflow, all_cash_events = process_all_transactions(tx_raw, df_stock_info)
    trades_df = apply_split_adjustments(trades_df)
    stock_dataframes = load_stock_data(DATA_FOLDER)
    full_date_range, holdings_over_time = reconstruct_holdings(trades_df, funding_cashflow)

    print("\nData pre-processing finished successfully.")
    return (
        funding_cashflow,
        all_cash_events,
        stock_dataframes,
        full_date_range,
        holdings_over_time,
        df_stock_info,
        trades_df,
    )


def main() -> None:
    # --- 1. Run the main data processing pipeline ONCE ---
    (
        funding_cashflow,
        all_cash_events,
        stock_dataframes,
        full_date_range,
        holdings_over_time,
        df_stock_info,
        trades_df,
    ) = run_once_data_pipeline()

    effective_benchmark, benchmark_note = _resolve_benchmark(DEFAULT_BENCHMARK, stock_dataframes)
    if effective_benchmark is None:
        _fatal("No benchmark data available to start the app.")
    if benchmark_note:
        print(f"    {benchmark_note}")

    # --- 2. Generate the initial figures and tables for the dashboard ---
    truthy = {"1", "true", "yes", "y", "on"}
    initial_cash_equivalent_tickers = []
    if "CashEquivalent" in df_stock_info.columns and "Ticker" in df_stock_info.columns:
        mask = (
            df_stock_info["CashEquivalent"]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.lower()
            .isin(truthy)
        )
        initial_cash_equivalent_tickers = _normalize_tickers(df_stock_info.loc[mask, "Ticker"].tolist())

    initial_performance_df = compute_portfolio_and_benchmark_values(
        full_date_range,
        holdings_over_time,
        stock_dataframes,
        effective_benchmark,
        funding_cashflow,
        all_cash_events,
        cash_equivalent_tickers=initial_cash_equivalent_tickers,
        trades_df=trades_df,
    )

    initial_performance_fig = plot_performance_summary(initial_performance_df, effective_benchmark)
    cashflow_fig = plot_cash_flow_statement(all_cash_events)
    initial_holdings_content = generate_holdings_content(
        holdings_over_time,
        stock_dataframes,
        df_stock_info,
        trades_df,
        effective_benchmark,
        full_date_range,
        initial_performance_df,
        all_cash_events,
        cash_equivalent_tickers=initial_cash_equivalent_tickers,
    )
    missing_tickers = _find_missing_price_files(trades_df["Ticker"], DATA_FOLDER)
    initial_summary_panel, initial_beta_df, initial_beta, initial_alpha = generate_performance_summary_panel(
        initial_performance_df,
        funding_cashflow,
        effective_benchmark,
        stock_dataframes,
        full_date_range,
        trades_df,
        all_cash_events,
    )
    initial_beta_scatter = generate_beta_scatter_plot(
        initial_beta_df, initial_beta, initial_alpha, effective_benchmark
    )

    initial_vol_fig, initial_vol_table = analyze_volatility_drivers(
        initial_performance_df, funding_cashflow, stock_dataframes, effective_benchmark
    )

    initial_yearly_table = generate_yearly_returns_table(
        initial_performance_df, funding_cashflow, stock_dataframes, effective_benchmark
    )
    initial_attribution_content = render_portfolio_attribution_content(
        holdings_over_time,
        trades_df,
        all_cash_events,
        stock_dataframes,
        df_stock_info,
        full_date_range.min(),
        full_date_range.max(),
        theme="light",
    )

    all_tickers = (
        pd.concat(
            [
                trades_df["Ticker"].dropna().astype(str).str.strip(),
                df_stock_info.get("Ticker", pd.Series(dtype=str)).dropna().astype(str).str.strip(),
                pd.Series(BENCHMARK_OPTIONS, dtype=str),
            ],
            ignore_index=True,
        )
        .replace("", pd.NA)
        .dropna()
        .unique()
        .tolist()
    )
    all_tickers = sorted(set(all_tickers))
    initial_stock_ticker = all_tickers[0] if all_tickers else None
    benchmark_candidates = [t for t in BENCHMARK_OPTIONS if t in stock_dataframes]
    other_candidates = sorted([t for t in stock_dataframes.keys() if t not in set(benchmark_candidates)])
    benchmark_dropdown_tickers = benchmark_candidates + other_candidates

    # --- 3. Initialize and define the layout of the Dash app ---
    app = dash.Dash(
        __name__,
        meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
    )
    app.title = "Portfolio Performance Dashboard"

    app.layout = html.Div(
        id="theme-root",
        className="theme theme--light",
        children=[
            dcc.Store(id="theme-store", storage_type="local", data="light"),
            html.Div(
                className="app-shell",
                children=[
                    dcc.Location(id="url", refresh=False),
                    html.Div(
                        className="app-header",
                        children=[
                            html.Div(
                                className="app-title",
                                children=[
                                    html.H1(children="Portfolio Performance Dashboard"),
                                    html.Div(
                                        "Holdings, performance metrics, and stock fundamentals in one place.",
                                        className="app-subtitle",
                                    ),
                                ],
                            ),
                            html.Div(
                                className="controls",
                                children=[
                                    html.Div(
                                        className="control-group control-group--field",
                                        children=[
                                            html.Span("Benchmark", className="control-label"),
                                            dcc.Dropdown(
                                                id="benchmark-selector",
                                                options=[
                                                    {"label": ticker, "value": ticker}
                                                    for ticker in benchmark_dropdown_tickers
                                                ],
                                                value=effective_benchmark,
                                                clearable=False,
                                                className="dropdown dropdown--benchmark",
                                            ),
                                        ],
                                    ),
                                    html.Div(
                                        className="control-group control-group--field control-group--period",
                                        children=[
                                            html.Span("Analysis Period", className="control-label"),
                                            html.Div(
                                                [
                                                    dcc.DatePickerRange(
                                                        id="date-range-picker",
                                                        min_date_allowed=full_date_range.min(),
                                                        max_date_allowed=full_date_range.max(),
                                                        start_date=full_date_range.min(),
                                                        end_date=full_date_range.max(),
                                                        display_format="YYYY-MM-DD",
                                                    ),
                                                    html.Button(
                                                        "Reset Dates",
                                                        id="reset-date-btn",
                                                        n_clicks=0,
                                                        className="btn",
                                                    ),
                                                ],
                                                className="control-row control-row--period",
                                            ),
                                        ],
                                    ),
                                    html.Div(
                                        className="control-group control-group--field",
                                        children=[
                                            html.Span("Theme", className="control-label"),
                                            html.Button(
                                                "Dark mode",
                                                id="theme-toggle-btn",
                                                n_clicks=0,
                                                className="btn",
                                            ),
                                        ],
                                    ),
                                    html.Div(
                                        className="control-group control-group--field control-group--cash",
                                        children=[
                                            html.Span("Cash Equivalents", className="control-label"),
                                            html.Div(
                                                [
                                                    dcc.Dropdown(
                                                        id="cash-equivalent-selector",
                                                        options=[{"label": t, "value": t} for t in all_tickers],
                                                        value=initial_cash_equivalent_tickers,
                                                        multi=True,
                                                        placeholder="Select tickers treated as cash",
                                                        className="dropdown dropdown--cash",
                                                        persistence=True,
                                                        persistence_type="local",
                                                    ),
                                                    html.Button(
                                                        "Save",
                                                        id="save-cash-equivalents-btn",
                                                        n_clicks=0,
                                                        className="btn",
                                                    ),
                                                ],
                                                className="control-row control-row--cash",
                                            ),
                                            html.Span(
                                                id="cash-equivalent-save-status",
                                                className="control-help",
                                            ),
                                        ],
                                    ),
                                ],
                            ),
                        ],
                    ),
                    dcc.Store(id="missing-tickers-store", data=missing_tickers),
                    html.Div(
                        id="missing-data-banner",
                        className="banner banner--warning",
                        style={"display": "block" if missing_tickers else "none"},
                        children=[
                            html.Div(
                                [
                                    html.Strong("Missing price data: "),
                                    html.Span(", ".join(missing_tickers)),
                                ],
                                id="missing-data-text",
                                style={"marginBottom": "8px"},
                            ),
                            html.Div(
                                [
                                    html.Button(
                                        "Download missing data",
                                        id="download-missing-btn",
                                        n_clicks=0,
                                        disabled=not bool(missing_tickers),
                                        className="btn btn--primary",
                                    ),
                                    html.Span(id="download-status", style={"fontSize": "14px"}),
                                ],
                                className="banner__actions",
                            ),
                        ],
                    ),
                    dcc.Tabs(
                        id="tabs-main",
                        value="tab-holdings",
                        className="tabs",
                        parent_className="tabs-container",
                        content_className="tab-content",
                        children=[
                            dcc.Tab(
                                label="Current Holdings",
                                value="tab-holdings",
                                children=[html.Div(id="holdings-content", children=initial_holdings_content)],
                                className="tab",
                                selected_className="tab--selected",
                            ),
                            dcc.Tab(
                                label="Performance Analysis",
                                value="tab-performance",
                                children=[
                                    html.Div(
                                        id="performance-tab-content",
                                        children=[
                                            initial_summary_panel,
                                            dcc.Graph(
                                                id="performance-graph",
                                                figure=initial_performance_fig,
                                                className="dash-graph",
                                            ),
                                            initial_yearly_table,
                                            html.Hr(),
                                            initial_vol_table,
                                            dcc.Graph(figure=initial_vol_fig, className="dash-graph"),
                                            html.Hr(),
                                            dcc.Graph(
                                                id="beta-scatter-plot",
                                                figure=initial_beta_scatter,
                                                className="dash-graph",
                                            ),
                                        ],
                                    )
                                ],
                                className="tab",
                                selected_className="tab--selected",
                            ),
                            dcc.Tab(
                                label="Attribution",
                                value="tab-attribution",
                                children=[html.Div(id="attribution-tab-content", children=initial_attribution_content)],
                                className="tab",
                                selected_className="tab--selected",
                            ),
                            dcc.Tab(
                                label="Stock Details",
                                value="tab-stock",
                                children=[
                                    html.Div(
                                        [
                                            html.Div(
                                                [
                                                    html.Span("Ticker", className="control-label"),
                                                    dcc.Dropdown(
                                                        id="stock-ticker-selector",
                                                        options=[{"label": t, "value": t} for t in all_tickers],
                                                        value=initial_stock_ticker,
                                                        clearable=True,
                                                        className="dropdown dropdown--stock",
                                                    ),
                                                ],
                                                className="control-group",
                                            ),
                                            html.Div(
                                                [
                                                    html.Span("Price Range", className="control-label"),
                                                    dcc.RadioItems(
                                                        id="stock-price-range",
                                                        options=[
                                                            {"label": "1y", "value": "1y"},
                                                            {"label": "2y", "value": "2y"},
                                                            {"label": "5y", "value": "5y"},
                                                            {"label": "All", "value": "all"},
                                                        ],
                                                        value="2y",
                                                        labelStyle={
                                                            "display": "inline-block",
                                                            "marginRight": "12px",
                                                        },
                                                        inputStyle={"marginRight": "4px"},
                                                    ),
                                                ],
                                                className="control-group",
                                            ),
                                            html.Div(id="stock-fundamentals-summary"),
                                            html.Div(id="stock-dividend-kpis"),
                                            dcc.Graph(id="stock-price-graph", className="dash-graph"),
                                            html.Div(id="stock-trade-history"),
                                            dcc.Graph(id="stock-pe-graph", className="dash-graph"),
                                            dcc.Graph(id="stock-earnings-graph", className="dash-graph"),
                                            dcc.Graph(id="stock-dividends-graph", className="dash-graph"),
                                            dcc.Graph(id="stock-fx-attribution-graph", className="dash-graph"),
                                            html.Div(id="stock-growth-table"),
                                        ]
                                    )
                                ],
                                className="tab",
                                selected_className="tab--selected",
                            ),
                            dcc.Tab(
                                label="Cash Flow Analysis",
                                value="tab-cashflow",
                                children=[
                                    dcc.Graph(
                                        id="cashflow-graph",
                                        figure=cashflow_fig,
                                        className="dash-graph",
                                    )
                                ],
                                className="tab",
                                selected_className="tab--selected",
                            ),
                        ],
                    ),
                ],
            ),
        ]
    )

    @app.callback(
        Output("theme-store", "data"),
        Input("theme-toggle-btn", "n_clicks"),
        State("theme-store", "data"),
        prevent_initial_call=True,
    )
    def toggle_theme(n_clicks, current_theme: str):
        theme = _normalize_theme(current_theme)
        return "dark" if theme == "light" else "light"

    @app.callback(
        [Output("theme-root", "className"), Output("theme-toggle-btn", "children")],
        [Input("theme-store", "data")],
    )
    def apply_theme(theme: str):
        normalized = _normalize_theme(theme)
        next_label = "Dark mode" if normalized == "light" else "Light mode"
        return f"theme theme--{normalized}", next_label

    @app.callback(
        Output("cashflow-graph", "figure"),
        [Input("theme-store", "data")],
    )
    def update_cashflow_graph(theme: str):
        return plot_cash_flow_statement(all_cash_events, theme=theme)

    # --- 4. CALLBACK FOR RESET BUTTON ---
    @app.callback(
        [Output("date-range-picker", "start_date"), Output("date-range-picker", "end_date")],
        [Input("reset-date-btn", "n_clicks")],
        [State("date-range-picker", "min_date_allowed"), State("date-range-picker", "max_date_allowed")],
    )
    def reset_dates(n_clicks, min_date, max_date):
        if n_clicks > 0:
            return min_date, max_date
        return dash.no_update, dash.no_update

    @app.callback(
        [Output("tabs-main", "value"), Output("stock-ticker-selector", "value")],
        [Input("url", "search")],
    )
    def sync_from_url(search: str):
        if not search:
            return dash.no_update, dash.no_update
        qs = parse_qs(search.lstrip("?"))
        ticker = (qs.get("ticker") or [None])[0]
        tab = (qs.get("tab") or [None])[0]

        next_tab = (
            tab
            if tab in {"tab-holdings", "tab-stock", "tab-performance", "tab-attribution", "tab-cashflow"}
            else dash.no_update
        )
        next_ticker = ticker if ticker in all_tickers else dash.no_update
        return next_tab, next_ticker

    @app.callback(
        Output("attribution-tab-content", "children"),
        [
            Input("date-range-picker", "start_date"),
            Input("date-range-picker", "end_date"),
            Input("theme-store", "data"),
        ],
    )
    def update_attribution_tab(start_date, end_date, theme: str):
        return render_portfolio_attribution_content(
            holdings_over_time,
            trades_df,
            all_cash_events,
            stock_dataframes,
            df_stock_info,
            start_date,
            end_date,
            theme=theme,
        )

    @app.callback(
        [
            Output("stock-fundamentals-summary", "children"),
            Output("stock-dividend-kpis", "children"),
            Output("stock-price-graph", "figure"),
            Output("stock-pe-graph", "figure"),
            Output("stock-pe-graph", "style"),
            Output("stock-earnings-graph", "figure"),
            Output("stock-earnings-graph", "style"),
            Output("stock-dividends-graph", "figure"),
            Output("stock-dividends-graph", "style"),
            Output("stock-fx-attribution-graph", "figure"),
            Output("stock-fx-attribution-graph", "style"),
            Output("stock-growth-table", "children"),
            Output("stock-trade-history", "children"),
        ],
        [
            Input("stock-ticker-selector", "value"),
            Input("stock-price-range", "value"),
            Input("theme-store", "data"),
        ],
    )
    def update_stock_details(selected_ticker: str, price_range: str, theme: str):
        if not selected_ticker:
            empty = dash.no_update
            return (
                html.Div("Select a ticker to view details.", style={"textAlign": "center", "padding": "20px"}),
                html.Div(),
                empty,
                empty,
                {"display": "none"},
                empty,
                {"display": "none"},
                empty,
                {"display": "none"},
                empty,
                {"display": "none"},
                html.Div(),
                html.Div(),
            )

        fundamentals = load_cached_fundamentals(selected_ticker)
        summary = render_fundamentals_summary(fundamentals, selected_ticker)
        dividend_kpis = render_dividend_kpis(trades_df, holdings_over_time, all_cash_events, selected_ticker)
        lookback_years = None
        if price_range in {"1y", "2y", "5y"}:
            lookback_years = int(price_range.rstrip("y"))
        price_fig = plot_stock_price_with_trades(
            selected_ticker,
            stock_dataframes,
            trades_df,
            lookback_years=lookback_years,
            theme=theme,
        )
        pe_fig = plot_pe_ratio(selected_ticker, stock_dataframes, fundamentals, theme=theme)
        earnings_fig = plot_quarterly_earnings(fundamentals, selected_ticker, theme=theme)
        dividends_fig = plot_dividends_and_taxes(all_cash_events, selected_ticker, theme=theme)
        fx_fig = plot_fx_attribution(selected_ticker, stock_dataframes, fundamentals, theme=theme)
        growth_table = render_quarterly_growth_table(fundamentals, selected_ticker)
        trades_table = render_trade_history_table(trades_df, selected_ticker)
        return (
            summary,
            dividend_kpis,
            price_fig,
            pe_fig,
            _hide_if_empty(pe_fig),
            earnings_fig,
            _hide_if_empty(earnings_fig),
            dividends_fig,
            _hide_if_empty(dividends_fig),
            fx_fig,
            _hide_if_empty(fx_fig),
            growth_table,
            trades_table,
        )

    # --- 5. Define the callback to update the dashboard ---
    @app.callback(
        [
            Output("performance-tab-content", "children"),
            Output("holdings-content", "children"),
        ],
        [
            Input("benchmark-selector", "value"),
            Input("date-range-picker", "start_date"),
            Input("date-range-picker", "end_date"),
            Input("cash-equivalent-selector", "value"),
            Input("theme-store", "data"),
        ],
    )
    def update_benchmark_views(selected_benchmark, start_date, end_date, cash_equivalent_tickers, theme: str):
        normalized_cash_equivalents = _normalize_tickers(cash_equivalent_tickers or [])
        print(
            f"\n--> Callback triggered: benchmark '{selected_benchmark}' | period {start_date} -> {end_date}",
            flush=True,
        )

        effective_benchmark, benchmark_note = _resolve_benchmark(selected_benchmark, stock_dataframes)
        if effective_benchmark is None:
            return html.Div("No benchmark data available."), dash.no_update

        full_performance_df = compute_portfolio_and_benchmark_values(
            full_date_range,
            holdings_over_time,
            stock_dataframes,
            effective_benchmark,
            funding_cashflow,
            all_cash_events,
            cash_equivalent_tickers=normalized_cash_equivalents,
            trades_df=trades_df,
        )

        start_dt = pd.Timestamp(start_date)
        end_dt = pd.Timestamp(end_date)

        sliced_performance_df = full_performance_df[
            (full_performance_df.index >= start_dt) & (full_performance_df.index <= end_dt)
        ].copy()

        sliced_funding_cashflow = funding_cashflow[
            (funding_cashflow["DateTime"] >= start_dt) & (funding_cashflow["DateTime"] <= end_dt)
        ].copy()

        if start_dt > full_date_range.min() and not sliced_performance_df.empty:
            start_portfolio_val = sliced_performance_df["Actual_Portfolio_Value"].iloc[0]
            synthetic_flow = pd.DataFrame([{"DateTime": start_dt, "Cash_Change": start_portfolio_val}])
            sliced_funding_cashflow = pd.concat([sliced_funding_cashflow, synthetic_flow], ignore_index=True)

        updated_fig = plot_performance_summary(sliced_performance_df, effective_benchmark, theme=theme)

        holdings_component = generate_holdings_content(
            holdings_over_time,
            stock_dataframes,
            df_stock_info,
            trades_df,
            effective_benchmark,
            full_date_range,
            full_performance_df,
            all_cash_events,
            cash_equivalent_tickers=_normalize_tickers(cash_equivalent_tickers or []),
        )

        summary_panel, beta_df, beta_val, alpha_val = generate_performance_summary_panel(
            sliced_performance_df,
            sliced_funding_cashflow,
            effective_benchmark,
            stock_dataframes,
            full_date_range,
            trades_df,
            all_cash_events,
        )
        beta_scatter_fig = generate_beta_scatter_plot(beta_df, beta_val, alpha_val, effective_benchmark, theme=theme)

        vol_fig, vol_table = analyze_volatility_drivers(
            sliced_performance_df,
            sliced_funding_cashflow,
            stock_dataframes,
            effective_benchmark,
            theme=theme,
        )

        updated_yearly_table = generate_yearly_returns_table(
            sliced_performance_df, sliced_funding_cashflow, stock_dataframes, effective_benchmark
        )

        benchmark_banner = None
        if benchmark_note:
            benchmark_banner = html.Div(
                benchmark_note,
                className="banner banner--info",
            )

        performance_tab_content = html.Div(
            [
                benchmark_banner if benchmark_banner else html.Div(),
                summary_panel,
                dcc.Graph(figure=updated_fig, className="dash-graph"),
                updated_yearly_table,
                html.Hr(),
                vol_table,
                dcc.Graph(figure=vol_fig, className="dash-graph"),
                html.Hr(),
                dcc.Graph(figure=beta_scatter_fig, className="dash-graph"),
            ]
        )

        return performance_tab_content, holdings_component

    @app.callback(
        Output("cash-equivalent-save-status", "children"),
        Input("save-cash-equivalents-btn", "n_clicks"),
        State("cash-equivalent-selector", "value"),
        prevent_initial_call=True,
    )
    def save_cash_equivalent_settings(n_clicks, cash_equivalent_tickers):
        tickers = _normalize_tickers(cash_equivalent_tickers or [])
        try:
            if os.path.exists(STOCK_INFO_FILE_PATH):
                df = pd.read_csv(STOCK_INFO_FILE_PATH, dtype=str)
            else:
                df = pd.DataFrame(columns=["Product", "Ticker", "CashEquivalent"])

            if "Product" not in df.columns:
                df["Product"] = ""
            if "Ticker" not in df.columns:
                df["Ticker"] = ""
            if "CashEquivalent" not in df.columns:
                df["CashEquivalent"] = "0"

            df["Ticker"] = df["Ticker"].fillna("").astype(str).str.strip()
            df["CashEquivalent"] = df["Ticker"].isin(tickers).map({True: "1", False: "0"})
            df.to_csv(STOCK_INFO_FILE_PATH, index=False, encoding="utf-8")

            if "CashEquivalent" in df_stock_info.columns and "Ticker" in df_stock_info.columns:
                df_stock_info["Ticker"] = df_stock_info["Ticker"].fillna("").astype(str).str.strip()
                df_stock_info["CashEquivalent"] = df_stock_info["Ticker"].isin(tickers).map({True: "1", False: "0"})

            return f"Saved ({len(tickers)})."
        except Exception as e:
            return f"Save failed: {e}"

    @app.callback(
        Output("download-status", "children"),
        Output("download-missing-btn", "disabled"),
        Output("missing-data-text", "children"),
        Output("missing-data-banner", "style"),
        Output("missing-tickers-store", "data"),
        Input("download-missing-btn", "n_clicks"),
        State("missing-tickers-store", "data"),
        prevent_initial_call=True,
    )
    def download_missing_data(n_clicks, tickers):
        banner_style = {"display": "block"}
        if not tickers:
            return (
                "No missing tickers.",
                True,
                [html.Strong("Missing price data: "), html.Span("None")],
                banner_style,
                [],
            )
        try:
            from update_stock_data import download_ticker_data

            download_ticker_data(tickers, DATA_FOLDER)
        except SystemExit:
            return (
                "Download skipped: yfinance is not installed.",
                False,
                [html.Strong("Missing price data: "), html.Span(", ".join(tickers))],
                banner_style,
                tickers,
            )
        except Exception as e:
            return (
                f"Download failed: {e}",
                False,
                [html.Strong("Missing price data: "), html.Span(", ".join(tickers))],
                banner_style,
                tickers,
            )
        success_text = f"Downloaded data for {len(tickers)} tickers. Refresh the page to load new plots."
        return (
            success_text,
            True,
            [html.Strong("Missing price data: "), html.Span("All data downloaded")],
            banner_style,
            [],
        )

    print(f"\n--> Starting Dash server on http://127.0.0.1:{DASH_PORT}/")
    app.run_server(port=DASH_PORT, debug=False)


if __name__ == "__main__":
    main()
