# swing_v2_frozen_daily_dashboard.py
# Frozen daily candidate dashboard with dynamic intraday execution state.

import pandas as pd
import numpy as np
import streamlit as st

from swing_v2_core import (
    APP_UNIVERSE,
    BREADTH_SYMBOLS,
    get_price_data,
    add_daily_indicators,
    add_intraday_indicators,
    calculate_market_breadth_from_data,
    evaluate_daily_candidate,
    evaluate_intraday_execution,
)

try:
    from streamlit_autorefresh import st_autorefresh
except Exception:
    st_autorefresh = None


st.set_page_config(
    page_title="Swing v2 Frozen Daily Dashboard",
    page_icon="📊",
    layout="wide",
)


@st.cache_data(ttl=900)
def cached_daily(symbol, period="1y"):
    return add_daily_indicators(get_price_data(symbol, period=period, interval="1d"))


@st.cache_data(ttl=300)
def cached_intraday(symbol, period, interval):
    return add_intraday_indicators(get_price_data(symbol, period=period, interval=interval))


@st.cache_data(ttl=900)
def cached_breadth():
    data = {}
    for s in BREADTH_SYMBOLS:
        data[s] = cached_daily(s, "1y")
    return calculate_market_breadth_from_data(data)


st.sidebar.title("Swing v2 Controls")

auto_refresh_enabled = st.sidebar.toggle("Enable Intraday Auto Refresh", value=False)
refresh_minutes = st.sidebar.selectbox("Refresh interval", [15, 30, 60, 120], index=1)

if auto_refresh_enabled and st_autorefresh is not None:
    st_autorefresh(interval=refresh_minutes * 60 * 1000, key="swing_v2_frozen_refresh")

if st.sidebar.button("Refresh Now"):
    st.cache_data.clear()
    st.rerun()

st.sidebar.divider()

symbol = st.sidebar.selectbox("Primary ticker", APP_UNIVERSE, index=0)

st.sidebar.divider()
st.sidebar.subheader("Risk Inputs")

account_size = st.sidebar.number_input("Account Size ($)", min_value=500.0, value=10000.0, step=500.0)
risk_pct = st.sidebar.slider("Risk per Swing Trade (%)", 0.25, 5.0, 1.0, 0.25)
option_price = st.sidebar.number_input("Estimated Option Premium ($)", min_value=0.05, value=8.00, step=0.05)
stop_loss_pct = st.sidebar.slider("Option Stop Loss (%)", 10, 70, 35, 5)

st.sidebar.caption("Universe is locked to SPY, QQQ, DIA, IWM, VTI, XLK, SMH, SOXX, XLY, XLI.")


spy_daily = cached_daily("SPY", "1y")
qqq_daily = cached_daily("QQQ", "1y")
vix_daily = cached_daily("^VIX", "6mo")
breadth, positive, negative, breadth_df = cached_breadth()


def evaluate_symbol_full(ticker):
    daily = cached_daily(ticker, "1y")
    h1 = cached_intraday(ticker, "60d", "1h")
    m15 = cached_intraday(ticker, "60d", "15m")

    candidate = evaluate_daily_candidate(
        symbol=ticker,
        daily_df=daily,
        spy_daily=spy_daily,
        qqq_daily=qqq_daily,
        vix_daily=vix_daily,
        breadth=breadth,
    )

    full = evaluate_intraday_execution(
        symbol=ticker,
        candidate_result=candidate,
        df_1h=h1,
        df_15m=m15,
        daily_df=daily,
        account_size=account_size,
        risk_pct=risk_pct,
        option_price=option_price,
        stop_loss_pct=stop_loss_pct,
    )

    return full, daily, h1, m15


result, symbol_daily, symbol_1h, symbol_15m = evaluate_symbol_full(symbol)

st.title("Swing Options Dashboard v2")
st.caption("Frozen daily candidate tier + dynamic intraday execution state. Call-focused ETF swing framework.")

with st.expander("Architecture", expanded=True):
    st.markdown("""
    **Daily layer is the candidate filter.**  
    It should be interpreted as the after-close or premarket candidate state.

    **Intraday layer is the execution filter.**  
    It updates during the trading day using 1H and 15M data.

    This means:

    - Daily Candidate Tier should be treated as fixed for the trading day.
    - Intraday State can change during the day.
    - The app universe is limited to: SPY, QQQ, DIA, IWM, VTI, XLK, SMH, SOXX, XLY, XLI.
    """)

top = st.columns(5)
top[0].metric("Ticker", result.get("Symbol", symbol))
top[1].metric("Close", f"${result.get('Close', np.nan):,.2f}" if pd.notna(result.get("Close", np.nan)) else "N/A")
top[2].metric("Daily Candidate", result.get("Daily Candidate Tier", "N/A"))
top[3].metric("Intraday State", result.get("Intraday State", "N/A"))
top[4].metric("Execution", result.get("Preferred Execution", "N/A"))

st.divider()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Daily Quality Score", result.get("Daily Quality Score", "N/A"))
c2.metric("Entry Timing Score", result.get("Entry Timing Score", "N/A"))
c3.metric("RS vs SPY", f"{result.get('RS vs SPY', np.nan):.2f}%" if pd.notna(result.get("RS vs SPY", np.nan)) else "N/A")
c4.metric("Market Breadth", f"{breadth:.2f}", f"{positive} bullish / {negative} not bullish")

st.subheader("Interpretation")

state = result.get("Intraday State", "N/A")
candidate = result.get("Daily Candidate Tier", "N/A")

if state == "ACTIVE ENTRY":
    st.success(f"### {candidate} — {state}")
elif state in ["WAIT", "WATCH", "WATCH ACTIVE"]:
    st.info(f"### {candidate} — {state}")
elif state == "INVALIDATED / WEAK INTRADAY":
    st.warning(f"### {candidate} — {state}")
else:
    st.error(f"### {candidate} — {state}")

st.write(f"**Daily Candidate Reason:** {result.get('Daily Candidate Reason', 'N/A')}")
st.write(f"**Intraday Reason:** {result.get('Intraday Reason', 'N/A')}")
st.write(f"**Preferred Execution:** {result.get('Preferred Execution', 'N/A')}")

st.divider()

score_left, score_right = st.columns(2)

with score_left:
    st.subheader("Frozen Daily Quality Components")
    daily_components = result.get("Daily Components", {})
    if daily_components:
        daily_df = pd.DataFrame([{"Component": k, "Points": v} for k, v in daily_components.items()])
        st.dataframe(daily_df, use_container_width=True)
        st.bar_chart(daily_df.set_index("Component"))
    else:
        st.info("No daily component data.")

with score_right:
    st.subheader("Dynamic Entry Timing Components")
    entry_components = result.get("Entry Components", {})
    if entry_components:
        entry_df = pd.DataFrame([{"Component": k, "Points": v} for k, v in entry_components.items()])
        st.dataframe(entry_df, use_container_width=True)
        st.bar_chart(entry_df.set_index("Component"))
    else:
        st.info("No entry component data.")

st.divider()

m1, m2, m3, m4 = st.columns(4)
m1.metric("Market", result.get("Market Environment", "N/A"), f"Score {result.get('Market Score', 'N/A')}")
m2.metric("Trend", result.get("Daily Trend", "N/A"), f"Score {result.get('Trend Score', 'N/A')}")
m3.metric("Setup", result.get("Daily Setup", "N/A"), f"Score {result.get('Setup Score', 'N/A')}")
m4.metric("Persistence", result.get("Persistence", "N/A"), f"Score {result.get('Persistence Score', 'N/A')}")

st.divider()

left, right = st.columns([1.2, 1])

with left:
    st.subheader("Reason Detail")
    for title, key in [
        ("Market Reasons", "Market Reasons"),
        ("Daily Trend Reasons", "Trend Reasons"),
        ("Daily Setup Reasons", "Setup Reasons"),
        ("Persistence Reasons", "Persistence Reasons"),
        ("Intraday Entry Reasons", "Entry Reasons"),
    ]:
        st.write(f"**{title}:**")
        for r in result.get(key, []):
            st.write(f"- {r}")

with right:
    st.subheader("Risk Box")
    st.write(f"**Contracts:** {result.get('Contracts', 'N/A')}")
    st.write(f"**Risk dollars:** ${result.get('Risk Dollars', 0):,.2f}")
    st.write(f"**Risk per contract:** ${result.get('Risk Per Contract', 0):,.2f}")
    st.write(f"**Max premium deployed:** ${result.get('Max Premium', 0):,.2f}")
    stop = result.get("Stop Price", np.nan)
    st.write(f"**Stock stop reference:** {'N/A' if pd.isna(stop) else f'${stop:,.2f}'}")

st.divider()

st.subheader("Charts")

tab1, tab2, tab3 = st.tabs(["Daily", "1H", "15M"])

with tab1:
    if not symbol_daily.empty:
        chart_df = symbol_daily.set_index("date")[["Close", "EMA_20", "EMA_50", "EMA_200"]].tail(220)
        st.line_chart(chart_df, use_container_width=True)
    else:
        st.info("No daily data.")

with tab2:
    if not symbol_1h.empty:
        chart_df = symbol_1h.set_index("date")[["Close", "EMA_21", "EMA_50", "VWAP"]].tail(160)
        st.line_chart(chart_df, use_container_width=True)
    else:
        st.info("No 1H data.")

with tab3:
    if not symbol_15m.empty:
        chart_df = symbol_15m.set_index("date")[["Close", "EMA_21", "EMA_50", "VWAP"]].tail(160)
        st.line_chart(chart_df, use_container_width=True)
    else:
        st.info("No 15M data.")

st.divider()

st.subheader("ETF Universe Dashboard")

rows = []

for ticker in APP_UNIVERSE:
    try:
        r, _, _, _ = evaluate_symbol_full(ticker)
        rows.append({
            "Symbol": ticker,
            "Close": round(r.get("Close", np.nan), 2) if pd.notna(r.get("Close", np.nan)) else np.nan,
            "Daily Candidate": r.get("Daily Candidate Tier", "N/A"),
            "Intraday State": r.get("Intraday State", "N/A"),
            "Daily Quality": r.get("Daily Quality Score", np.nan),
            "Entry Score": r.get("Entry Timing Score", np.nan),
            "RS vs SPY": round(r.get("RS vs SPY", np.nan), 2) if pd.notna(r.get("RS vs SPY", np.nan)) else np.nan,
            "RVOL": round(r.get("RVOL", np.nan), 2) if pd.notna(r.get("RVOL", np.nan)) else np.nan,
            "Execution": r.get("Preferred Execution", "N/A"),
            "Daily Reason": r.get("Daily Candidate Reason", "N/A"),
            "Intraday Reason": r.get("Intraday Reason", "N/A"),
        })
    except Exception as e:
        rows.append({"Symbol": ticker, "Daily Candidate": "ERROR", "Intraday Reason": str(e)})

universe_df = pd.DataFrame(rows)

if not universe_df.empty:
    universe_df = universe_df.sort_values(
        by=["Daily Quality", "Entry Score"],
        ascending=False,
        na_position="last"
    )
    st.dataframe(universe_df, use_container_width=True)

    csv = universe_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download ETF Universe Snapshot",
        data=csv,
        file_name="swing_v2_etf_universe_snapshot.csv",
        mime="text/csv",
    )

st.divider()

st.subheader("Breadth Components")
st.dataframe(breadth_df, use_container_width=True)
