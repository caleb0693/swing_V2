# swing_v2_frozen_daily_backtester.py
# Daily historical tester for frozen daily candidate tier logic.
# Tests the daily candidate layer only.
#
# Entry assumption:
# Signal generated after daily close.
# Entry next trading day's open.
# Exit after selected holding period.

from datetime import date, timedelta

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from swing_v2_core import (
    APP_UNIVERSE,
    BREADTH_SYMBOLS,
    get_price_data_by_dates,
    add_daily_indicators,
    calculate_market_breadth_from_data,
    calc_relative_strength,
    classify_market_environment,
    classify_daily_trend,
    classify_daily_setup,
    classify_daily_persistence,
    daily_setup_decision,
    score_daily_quality,
    classify_daily_candidate_tier,
)


st.set_page_config(
    page_title="Swing v2 Frozen Daily Backtester",
    page_icon="🧪",
    layout="wide",
)


def download_daily(symbol, start, end):
    df = get_price_data_by_dates(symbol, start=start, end=end, interval="1d", auto_adjust=False)
    return add_daily_indicators(df)


def historical_breadth_at_date(breadth_data, current_date):
    sliced = {}
    for symbol, df in breadth_data.items():
        sub = df[df["date"] <= current_date].copy()
        if not sub.empty:
            sliced[symbol] = sub
    return calculate_market_breadth_from_data(sliced)


def run_daily_backtest(ticker, start_date, end_date, holding_days, include_tier_c=True):
    warmup_start = pd.to_datetime(start_date) - pd.Timedelta(days=430)
    end_plus = pd.to_datetime(end_date) + pd.Timedelta(days=10)

    symbol_df = download_daily(ticker, warmup_start, end_plus)
    spy_df = download_daily("SPY", warmup_start, end_plus)
    qqq_df = download_daily("QQQ", warmup_start, end_plus)
    vix_df = download_daily("^VIX", warmup_start, end_plus)

    breadth_data = {}
    for s in BREADTH_SYMBOLS:
        breadth_data[s] = download_daily(s, warmup_start, end_plus)

    if symbol_df.empty:
        return pd.DataFrame(), "No symbol data."

    rows = []

    test_dates = symbol_df[
        (symbol_df["date"] >= pd.to_datetime(start_date)) &
        (symbol_df["date"] <= pd.to_datetime(end_date))
    ]["date"].tolist()

    for dt in test_dates:
        sym_slice = symbol_df[symbol_df["date"] <= dt].copy()
        spy_slice = spy_df[spy_df["date"] <= dt].copy()
        qqq_slice = qqq_df[qqq_df["date"] <= dt].copy()
        vix_slice = vix_df[vix_df["date"] <= dt].copy()

        if len(sym_slice) < 220 or len(spy_slice) < 220 or len(qqq_slice) < 220:
            continue

        breadth, positive, negative, _ = historical_breadth_at_date(breadth_data, dt)

        rs, rs_label = calc_relative_strength(sym_slice, spy_slice)
        market_env, market_score, _ = classify_market_environment(spy_slice, qqq_slice, vix_slice, breadth)
        trend_label, trend_score, _ = classify_daily_trend(sym_slice, rs)
        setup_label, setup_score, _ = classify_daily_setup(sym_slice)
        persistence_label, persistence_score, _ = classify_daily_persistence(sym_slice)

        daily_state, daily_reason = daily_setup_decision(
            market_score=market_score,
            trend_score=trend_score,
            setup_score=setup_score,
            persistence_score=persistence_score,
            breadth=breadth,
        )

        daily_score, daily_components = score_daily_quality(
            market_score=market_score,
            breadth=breadth,
            rs_score=rs,
            trend_score=trend_score,
            setup_score=setup_score,
            persistence_score=persistence_score,
        )

        candidate_tier, candidate_reason = classify_daily_candidate_tier(daily_score, daily_state)

        if candidate_tier == "No Trade":
            continue

        if candidate_tier == "Tier C Candidate" and not include_tier_c:
            continue

        current_idx = symbol_df.index[symbol_df["date"] == dt]
        if len(current_idx) == 0:
            continue

        i = int(current_idx[0])
        entry_i = i + 1
        exit_i = entry_i + holding_days

        if exit_i >= len(symbol_df):
            continue

        entry_date = symbol_df.iloc[entry_i]["date"]
        exit_date = symbol_df.iloc[exit_i]["date"]
        entry_price = float(symbol_df.iloc[entry_i]["Open"])
        exit_price = float(symbol_df.iloc[exit_i]["Close"])

        trade_return = (exit_price / entry_price) - 1

        rows.append({
            "Signal Date": dt,
            "Entry Date": entry_date,
            "Exit Date": exit_date,
            "Ticker": ticker,
            "Daily Candidate": candidate_tier,
            "Daily Candidate Reason": candidate_reason,
            "Daily State": daily_state,
            "Daily Quality Score": daily_score,
            "Market Environment": market_env,
            "Market Score": market_score,
            "Trend": trend_label,
            "Trend Score": trend_score,
            "Setup": setup_label,
            "Setup Score": setup_score,
            "Persistence": persistence_label,
            "Persistence Score": persistence_score,
            "Breadth": breadth,
            "RS vs SPY": rs,
            "Entry Price": entry_price,
            "Exit Price": exit_price,
            "Trade Return": trade_return,
            "Win": bool(trade_return > 0),
            "Daily Reason": daily_reason,
        })

    return pd.DataFrame(rows), ""


def summarize(results):
    if results.empty:
        return pd.DataFrame()

    return (
        results.groupby(["Daily Candidate", "Daily State"])
        .agg(
            Signals=("Daily Candidate", "count"),
            Win_Rate=("Win", "mean"),
            Avg_Return=("Trade Return", "mean"),
            Median_Return=("Trade Return", "median"),
            Best_Return=("Trade Return", "max"),
            Worst_Return=("Trade Return", "min"),
            Avg_Daily_Quality=("Daily Quality Score", "mean"),
            Avg_RS=("RS vs SPY", "mean"),
        )
        .reset_index()
    )


def expectancy_stats(results):
    if results.empty:
        return {}

    wins = results[results["Trade Return"] > 0]["Trade Return"]
    losses = results[results["Trade Return"] <= 0]["Trade Return"]

    win_rate = len(wins) / len(results) if len(results) else np.nan
    avg_win = wins.mean() if len(wins) else 0
    avg_loss = losses.mean() if len(losses) else 0
    expectancy = win_rate * avg_win + (1 - win_rate) * avg_loss

    return {
        "Win Rate": win_rate,
        "Avg Win": avg_win,
        "Avg Loss": avg_loss,
        "Expectancy": expectancy,
        "Signals": len(results),
    }


st.sidebar.title("Frozen Daily Backtester")

ticker = st.sidebar.selectbox("Ticker", APP_UNIVERSE, index=0)

start_date = st.sidebar.date_input(
    "Start date",
    value=date.today() - timedelta(days=365 * 3),
)

end_date = st.sidebar.date_input(
    "End date",
    value=date.today(),
)

holding_days = st.sidebar.selectbox("Holding period after next-day open", [3, 5, 10, 15, 20, 30], index=2)

include_tier_c = st.sidebar.toggle(
    "Include Tier C Candidates",
    value=True,
)

run = st.sidebar.button("Run Backtest")

st.title("Swing v2 Frozen Daily Candidate Backtester")
st.caption("Tests daily candidate tier only. Entry is next trading day's open.")

with st.expander("Interpretation", expanded=True):
    st.markdown("""
    This tester evaluates the **frozen daily candidate tier**.

    - Candidate generated after daily close
    - Entry simulated next trading day's open
    - Exit simulated after selected holding period
    - Universe limited to SPY, QQQ, DIA, IWM, VTI, XLK, SMH, SOXX, XLY, XLI

    Intraday execution is not tested here.
    """)

if run:
    with st.spinner("Running daily candidate backtest..."):
        results, msg = run_daily_backtest(
            ticker=ticker,
            start_date=start_date,
            end_date=end_date,
            holding_days=holding_days,
            include_tier_c=include_tier_c,
        )

    if results.empty:
        st.warning(msg or "No completed candidate outcomes found.")
        st.stop()

    summary = summarize(results)
    stats = expectancy_stats(results)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Completed Signals", f"{stats['Signals']:,}")
    c2.metric("Win Rate", f"{stats['Win Rate']:.1%}")
    c3.metric("Avg Return", f"{results['Trade Return'].mean():.2%}")
    c4.metric("Expectancy", f"{stats['Expectancy']:.2%}")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Avg Win", f"{stats['Avg Win']:.2%}")
    c6.metric("Avg Loss", f"{stats['Avg Loss']:.2%}")
    c7.metric("Median Return", f"{results['Trade Return'].median():.2%}")
    c8.metric("Worst Return", f"{results['Trade Return'].min():.2%}")

    st.subheader("Summary by Daily Candidate")
    st.dataframe(
        summary.style.format({
            "Win_Rate": "{:.1%}",
            "Avg_Return": "{:.2%}",
            "Median_Return": "{:.2%}",
            "Best_Return": "{:.2%}",
            "Worst_Return": "{:.2%}",
            "Avg_Daily_Quality": "{:.1f}",
            "Avg_RS": "{:.2f}",
        }),
        use_container_width=True,
    )

    st.subheader("Trade Return Distribution")
    fig = px.histogram(
        results,
        x="Trade Return",
        color="Daily Candidate",
        nbins=40,
        title="Candidate Trade Returns",
    )
    fig.update_xaxes(tickformat=".1%")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Cumulative Return by Signal Sequence")
    timeline = results.copy()
    timeline["Cumulative Strategy Return"] = (1 + timeline["Trade Return"]).cumprod() - 1

    fig2 = px.line(
        timeline,
        x="Entry Date",
        y="Cumulative Strategy Return",
        color="Daily Candidate",
        title="Cumulative Directional Return by Signal Sequence",
    )
    fig2.update_yaxes(tickformat=".1%")
    st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Raw Results")
    display = results.copy()
    display["Trade Return"] = display["Trade Return"].map(lambda x: f"{x:.2%}" if pd.notna(x) else "")
    display["RS vs SPY"] = display["RS vs SPY"].map(lambda x: f"{x:.2f}" if pd.notna(x) else "")
    display["Breadth"] = display["Breadth"].map(lambda x: f"{x:.2f}" if pd.notna(x) else "")

    st.dataframe(display, use_container_width=True)

    csv = results.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download Backtest Results",
        data=csv,
        file_name=f"{ticker}_frozen_daily_backtest.csv",
        mime="text/csv",
    )

else:
    st.info("Choose settings and click **Run Backtest**.")
