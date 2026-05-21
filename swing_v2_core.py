# swing_v2_core.py
# Swing Options App v2 - Frozen Daily Candidate Architecture
# Daily layer = fixed candidate tier
# Intraday layer = dynamic execution status
# Default universe = SPY, QQQ, DIA, IWM, VTI, XLK, SMH, SOXX, XLY, XLI
# Decision support only. Not financial advice.

from __future__ import annotations

from typing import Dict, Optional, Tuple
import numpy as np
import pandas as pd
import yfinance as yf


APP_UNIVERSE = ["SPY", "QQQ", "DIA", "IWM", "VTI", "XLK", "SMH", "SOXX", "XLY", "XLI"]

BREADTH_SYMBOLS = [
    "SPY", "QQQ", "IWM",
    "XLK", "XLF", "XLV", "XLY", "XLI",
    "XLE", "XLP", "XLU", "XLB", "XLRE", "XLC"
]


# ============================================================
# Data
# ============================================================

def flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [c[0] for c in df.columns]
    return df


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    df = flatten_columns(df).copy()
    df = df.reset_index()

    if "Date" in df.columns:
        df = df.rename(columns={"Date": "date"})
    elif "Datetime" in df.columns:
        df = df.rename(columns={"Datetime": "date"})

    df["date"] = pd.to_datetime(df["date"])
    df = df.dropna(subset=["Close"])
    return df


def get_price_data(symbol: str, period: str = "1y", interval: str = "1d", auto_adjust: bool = False) -> pd.DataFrame:
    try:
        df = yf.download(symbol, period=period, interval=interval, auto_adjust=auto_adjust, progress=False)
    except Exception:
        return pd.DataFrame()
    return normalize_ohlcv(df)


def get_price_data_by_dates(symbol: str, start, end, interval: str = "1d", auto_adjust: bool = False) -> pd.DataFrame:
    try:
        df = yf.download(symbol, start=start, end=end, interval=interval, auto_adjust=auto_adjust, progress=False)
    except Exception:
        return pd.DataFrame()
    return normalize_ohlcv(df)


# ============================================================
# Indicators
# ============================================================

def add_daily_indicators(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    out = df.copy()

    out["EMA_8"] = out["Close"].ewm(span=8, adjust=False).mean()
    out["EMA_20"] = out["Close"].ewm(span=20, adjust=False).mean()
    out["EMA_50"] = out["Close"].ewm(span=50, adjust=False).mean()
    out["EMA_200"] = out["Close"].ewm(span=200, adjust=False).mean()

    out["SMA_20_Volume"] = out["Volume"].rolling(20).mean()
    out["RVOL"] = out["Volume"] / out["SMA_20_Volume"]

    out["Prev_Close"] = out["Close"].shift(1)
    out["TR"] = pd.concat(
        [
            out["High"] - out["Low"],
            (out["High"] - out["Prev_Close"]).abs(),
            (out["Low"] - out["Prev_Close"]).abs(),
        ],
        axis=1,
    ).max(axis=1)

    out["ATR_14"] = out["TR"].rolling(14).mean()
    out["High_20"] = out["High"].rolling(20).max()
    out["Low_20"] = out["Low"].rolling(20).min()
    out["High_50"] = out["High"].rolling(50).max()
    out["Low_50"] = out["Low"].rolling(50).min()

    out["Return_5D"] = out["Close"].pct_change(5) * 100
    out["Return_10D"] = out["Close"].pct_change(10) * 100
    out["Return_20D"] = out["Close"].pct_change(20) * 100

    out["EMA20_Slope_5D"] = out["EMA_20"] - out["EMA_20"].shift(5)
    out["EMA50_Slope_10D"] = out["EMA_50"] - out["EMA_50"].shift(10)

    delta = out["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss
    out["RSI_14"] = 100 - (100 / (1 + rs))

    return out


def add_intraday_indicators(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    out = df.copy()

    out["EMA_8"] = out["Close"].ewm(span=8, adjust=False).mean()
    out["EMA_21"] = out["Close"].ewm(span=21, adjust=False).mean()
    out["EMA_50"] = out["Close"].ewm(span=50, adjust=False).mean()

    out["SMA_20_Volume"] = out["Volume"].rolling(20).mean()
    out["RVOL"] = out["Volume"] / out["SMA_20_Volume"]

    out["Prev_Close"] = out["Close"].shift(1)
    out["TR"] = pd.concat(
        [
            out["High"] - out["Low"],
            (out["High"] - out["Prev_Close"]).abs(),
            (out["Low"] - out["Prev_Close"]).abs(),
        ],
        axis=1,
    ).max(axis=1)

    out["ATR_14"] = out["TR"].rolling(14).mean()
    out["High_20"] = out["High"].rolling(20).max()
    out["Low_20"] = out["Low"].rolling(20).min()

    out["session_date"] = pd.to_datetime(out["date"]).dt.date
    typical = (out["High"] + out["Low"] + out["Close"]) / 3
    out["PV"] = typical * out["Volume"]
    out["CumPV"] = out.groupby("session_date")["PV"].cumsum()
    out["CumVol"] = out.groupby("session_date")["Volume"].cumsum()
    out["VWAP"] = out["CumPV"] / out["CumVol"]

    delta = out["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss
    out["RSI_14"] = 100 - (100 / (1 + rs))

    out["Distance_From_VWAP_%"] = ((out["Close"] / out["VWAP"]) - 1) * 100
    out["Distance_From_EMA21_%"] = ((out["Close"] / out["EMA_21"]) - 1) * 100

    return out


# ============================================================
# Market / Daily Logic
# ============================================================

def calc_relative_strength(symbol_df: pd.DataFrame, benchmark_df: pd.DataFrame, lookback: int = 20):
    if symbol_df.empty or benchmark_df.empty or len(symbol_df) <= lookback or len(benchmark_df) <= lookback:
        return np.nan, "RS unavailable"

    stock_ret = (symbol_df["Close"].iloc[-1] / symbol_df["Close"].iloc[-lookback - 1] - 1) * 100
    bench_ret = (benchmark_df["Close"].iloc[-1] / benchmark_df["Close"].iloc[-lookback - 1] - 1) * 100
    rs = float(stock_ret - bench_ret)

    if rs >= 5:
        label = "Strong relative strength"
    elif rs > 0:
        label = "Positive relative strength"
    elif rs <= -5:
        label = "Strong relative weakness"
    else:
        label = "Negative relative strength"

    return rs, label


def calculate_market_breadth_from_data(data: Dict[str, pd.DataFrame]) -> Tuple[float, int, int, pd.DataFrame]:
    rows = []
    positive = 0
    negative = 0

    for symbol, df in data.items():
        if df.empty or len(df) < 60:
            continue

        last = df.iloc[-1]
        above_20 = bool(last["Close"] > last["EMA_20"])
        above_50 = bool(last["Close"] > last["EMA_50"])
        ema_alignment = bool(last["EMA_20"] > last["EMA_50"])
        bullish = above_20 and above_50 and ema_alignment

        if bullish:
            positive += 1
        else:
            negative += 1

        rows.append({
            "Symbol": symbol,
            "Close": round(float(last["Close"]), 2),
            "Above 20 EMA": above_20,
            "Above 50 EMA": above_50,
            "20 EMA > 50 EMA": ema_alignment,
            "5D Return %": round(float(last["Return_5D"]), 2) if pd.notna(last["Return_5D"]) else np.nan,
            "RVOL": round(float(last["RVOL"]), 2) if pd.notna(last["RVOL"]) else np.nan,
            "Bullish": bullish,
        })

    total = positive + negative
    breadth = 0.0 if total == 0 else (positive - negative) / total
    return float(breadth), positive, negative, pd.DataFrame(rows)


def classify_market_environment(spy_df, qqq_df, vix_df, breadth):
    reasons = []
    score = 0

    if spy_df.empty or qqq_df.empty or len(spy_df) < 60 or len(qqq_df) < 60:
        return "Unknown", 0, ["Missing SPY/QQQ data"]

    spy = spy_df.iloc[-1]
    qqq = qqq_df.iloc[-1]

    if spy["Close"] > spy["EMA_50"]:
        score += 1
        reasons.append("SPY above 50 EMA")
    else:
        score -= 1
        reasons.append("SPY below 50 EMA")

    if qqq["Close"] > qqq["EMA_50"]:
        score += 1
        reasons.append("QQQ above 50 EMA")
    else:
        score -= 1
        reasons.append("QQQ below 50 EMA")

    if spy["EMA_20"] > spy["EMA_50"]:
        score += 1
        reasons.append("SPY 20 EMA above 50 EMA")
    else:
        score -= 1
        reasons.append("SPY 20 EMA below 50 EMA")

    if breadth >= 0.50:
        score += 1
        reasons.append("Market breadth positive")
    elif breadth <= -0.50:
        score -= 1
        reasons.append("Market breadth negative")
    else:
        reasons.append("Market breadth mixed")

    if not vix_df.empty and len(vix_df) >= 20:
        vix = vix_df.iloc[-1]
        if vix["Close"] < 20:
            score += 1
            reasons.append("VIX below 20")
        elif vix["Close"] > 25:
            score -= 1
            reasons.append("VIX above 25")
        else:
            reasons.append("VIX neutral")
    else:
        reasons.append("VIX unavailable")

    if score >= 3:
        label = "Bullish Market Environment"
    elif score <= -3:
        label = "Bearish Market Environment"
    else:
        label = "Mixed / Caution Market Environment"

    return label, int(score), reasons


def classify_daily_trend(df, rs_score):
    reasons = []
    score = 0

    if df.empty or len(df) < 200:
        return "Unknown", 0, ["Not enough daily data"]

    last = df.iloc[-1]

    checks = [
        ("Close above 20 EMA", "Close below 20 EMA", last["Close"] > last["EMA_20"]),
        ("Close above 50 EMA", "Close below 50 EMA", last["Close"] > last["EMA_50"]),
        ("20 EMA above 50 EMA", "20 EMA below 50 EMA", last["EMA_20"] > last["EMA_50"]),
        ("Close above 200 EMA", "Close below 200 EMA", last["Close"] > last["EMA_200"]),
        ("20 EMA slope positive", "20 EMA slope negative", pd.notna(last["EMA20_Slope_5D"]) and last["EMA20_Slope_5D"] > 0),
    ]

    for pos, neg, condition in checks:
        if condition:
            score += 1
            reasons.append(pos)
        else:
            score -= 1
            reasons.append(neg)

    if pd.notna(rs_score):
        if rs_score > 0:
            score += 1
            reasons.append("Relative strength positive vs SPY")
        else:
            score -= 1
            reasons.append("Relative strength negative vs SPY")
    else:
        reasons.append("Relative strength unavailable")

    if score >= 4:
        label = "Bullish Daily Trend"
    elif score <= -4:
        label = "Bearish Daily Trend"
    else:
        label = "Mixed Daily Trend"

    return label, int(score), reasons


def classify_daily_setup(df):
    reasons = []
    score = 0

    if df.empty or len(df) < 60:
        return "Unknown", 0, ["Not enough daily structure data"]

    last = df.iloc[-1]
    prev = df.iloc[-2]

    breakout_20 = last["Close"] >= prev["High_20"]
    breakdown_20 = last["Close"] <= prev["Low_20"]

    if breakout_20:
        score += 2
        reasons.append("Close broke above prior 20-day high")
    elif breakdown_20:
        score -= 2
        reasons.append("Close broke below prior 20-day low")
    else:
        reasons.append("No 20-day breakout/breakdown")

    if last["Close"] > last["EMA_20"] and last["Low"] >= last["EMA_20"] * 0.995:
        score += 1
        reasons.append("Price holding near/above 20 EMA")
    elif last["Close"] < last["EMA_20"] and last["High"] <= last["EMA_20"] * 1.005:
        score -= 1
        reasons.append("Price rejected near/below 20 EMA")
    else:
        reasons.append("20 EMA structure neutral")

    if pd.notna(last["RVOL"]) and last["RVOL"] >= 1.2:
        if last["Close"] > last["Open"]:
            score += 1
            reasons.append("Bullish volume expansion")
        elif last["Close"] < last["Open"]:
            score -= 1
            reasons.append("Bearish volume expansion")
    else:
        reasons.append("No strong daily volume expansion")

    if score >= 2:
        label = "Bullish Daily Setup"
    elif score <= -2:
        label = "Bearish Daily Setup"
    else:
        label = "Developing / Neutral Daily Setup"

    return label, int(score), reasons


def classify_daily_persistence(df):
    if df.empty or len(df) < 10:
        return "Unknown", 0, ["Not enough persistence data"]

    recent = df.tail(5)
    reasons = []
    score = 0

    closes_above_20 = int((recent["Close"] > recent["EMA_20"]).sum())
    closes_below_20 = int((recent["Close"] < recent["EMA_20"]).sum())

    if closes_above_20 >= 4:
        score += 1
        reasons.append("At least 4 of last 5 closes above 20 EMA")
    elif closes_below_20 >= 4:
        score -= 1
        reasons.append("At least 4 of last 5 closes below 20 EMA")
    else:
        reasons.append("No clear 5-day EMA persistence")

    higher_closes = int((recent["Close"].diff() > 0).sum())
    lower_closes = int((recent["Close"].diff() < 0).sum())

    if higher_closes >= 3:
        score += 1
        reasons.append("Majority of recent closes rising")
    elif lower_closes >= 3:
        score -= 1
        reasons.append("Majority of recent closes falling")
    else:
        reasons.append("Recent close sequence mixed")

    recent_rvol = recent["RVOL"].dropna()
    if not recent_rvol.empty and recent_rvol.mean() >= 1.0:
        if score > 0:
            score += 1
            reasons.append("Recent volume supports bullish persistence")
        elif score < 0:
            score -= 1
            reasons.append("Recent volume supports bearish persistence")
        else:
            reasons.append("Volume normal but direction mixed")
    else:
        reasons.append("Recent RVOL below normal or unavailable")

    if score >= 2:
        label = "Bullish Persistence"
    elif score <= -2:
        label = "Bearish Persistence"
    else:
        label = "Mixed / Weak Persistence"

    return label, int(score), reasons


def daily_setup_decision(market_score, trend_score, setup_score, persistence_score, breadth):
    if market_score >= 2 and trend_score >= 4 and breadth >= 0:
        if setup_score >= 2 and persistence_score >= 1:
            return "CALL SETUP", "Daily chart supports a bullish swing candidate."
        if setup_score >= 0:
            return "CALL WATCH", "Bullish bias exists, but daily setup/persistence is not fully confirmed."
        return "NO TRADE", "Bullish market/trend exists, but daily setup conflicts."

    if market_score <= -2 and trend_score <= -4 and breadth <= 0:
        return "NO TRADE", "Bearish setups disabled in this call-focused version."

    return "NO TRADE", "Daily market, trend, and breadth are not aligned."


def score_daily_quality(market_score, breadth, rs_score, trend_score, setup_score, persistence_score):
    score = 0
    components = {}

    if market_score >= 4:
        pts = 20
    elif market_score == 3:
        pts = 17
    elif market_score == 2:
        pts = 13
    elif market_score == 1:
        pts = 7
    else:
        pts = 0
    components["Market Regime"] = pts
    score += pts

    if breadth >= 0.70:
        pts = 15
    elif breadth >= 0.50:
        pts = 12
    elif breadth >= 0.25:
        pts = 8
    elif breadth >= 0:
        pts = 4
    else:
        pts = 0
    components["Breadth"] = pts
    score += pts

    if pd.isna(rs_score):
        pts = 5
    elif rs_score >= 8:
        pts = 20
    elif rs_score >= 5:
        pts = 17
    elif rs_score > 0:
        pts = 13
    elif rs_score > -3:
        pts = 5
    else:
        pts = 0
    components["Relative Strength"] = pts
    score += pts

    if trend_score >= 6:
        pts = 20
    elif trend_score == 5:
        pts = 17
    elif trend_score == 4:
        pts = 14
    elif trend_score >= 2:
        pts = 8
    else:
        pts = 0
    components["Trend Alignment"] = pts
    score += pts

    if setup_score >= 4:
        pts = 15
    elif setup_score == 3:
        pts = 12
    elif setup_score == 2:
        pts = 10
    elif setup_score >= 0:
        pts = 5
    else:
        pts = 0
    components["Setup Structure"] = pts
    score += pts

    if persistence_score >= 3:
        pts = 10
    elif persistence_score == 2:
        pts = 8
    elif persistence_score == 1:
        pts = 5
    elif persistence_score == 0:
        pts = 2
    else:
        pts = 0
    components["Persistence"] = pts
    score += pts

    return int(score), components


def classify_daily_candidate_tier(daily_score, daily_state):
    """
    Frozen daily candidate logic:
    Tier A = confirmed + high quality
    Tier B = confirmed moderate quality OR strong developing setup
    Tier C = early/developing only
    """
    if daily_state == "CALL SETUP" and daily_score >= 80:
        return "Tier A Candidate", "Confirmed high-quality bullish daily candidate."

    if daily_state == "CALL SETUP" and daily_score >= 65:
        return "Tier B Candidate", "Confirmed moderate-quality bullish daily candidate."

    if daily_state == "CALL WATCH" and daily_score >= 70:
        return "Tier B Candidate", "Strong developing bullish daily candidate."

    if daily_state == "CALL WATCH" and daily_score >= 55:
        return "Tier C Candidate", "Early/developing bullish daily candidate."

    return "No Trade", "No valid bullish daily candidate."


# ============================================================
# Intraday Execution Logic
# ============================================================

def score_entry_timing(df_1h, df_15m):
    if df_1h is None or df_15m is None or df_1h.empty or df_15m.empty:
        return 0, {"Entry Data": 0}, ["Intraday data unavailable"]

    if len(df_1h) < 60 or len(df_15m) < 60:
        return 0, {"Entry Data": 0}, ["Insufficient intraday history"]

    h1 = df_1h.iloc[-1]
    m15 = df_15m.iloc[-1]

    score = 0
    components = {}
    reasons = []

    if h1["Close"] > h1["EMA_21"] > h1["EMA_50"]:
        pts = 10
        reasons.append("1H trend bullish")
    elif h1["Close"] > h1["EMA_21"]:
        pts = 6
        reasons.append("1H price above 21 EMA")
    else:
        pts = 0
        reasons.append("1H trend not bullish")
    components["1H Trend"] = pts
    score += pts

    pts = 10 if m15["Close"] > m15["VWAP"] else 0
    components["15M VWAP"] = pts
    reasons.append("15M close above VWAP" if pts else "15M close below VWAP")
    score += pts

    if m15["Close"] > m15["EMA_21"] > m15["EMA_50"]:
        pts = 10
        reasons.append("15M EMA alignment bullish")
    elif m15["Close"] > m15["EMA_21"]:
        pts = 6
        reasons.append("15M close above 21 EMA")
    else:
        pts = 0
        reasons.append("15M EMA alignment not bullish")
    components["15M EMA"] = pts
    score += pts

    if m15["Close"] >= m15["High_20"]:
        pts = 10
        reasons.append("15M breakout above recent range")
    elif m15["Close"] >= m15["High_20"] * 0.995:
        pts = 5
        reasons.append("15M near breakout level")
    else:
        pts = 0
        reasons.append("No 15M breakout confirmation")
    components["15M Breakout"] = pts
    score += pts

    if pd.notna(m15["RVOL"]) and m15["RVOL"] >= 1.2 and m15["Close"] > m15["Open"]:
        pts = 10
        reasons.append("Strong bullish 15M RVOL")
    elif pd.notna(m15["RVOL"]) and m15["RVOL"] >= 1.0:
        pts = 5
        reasons.append("Normal or improving 15M RVOL")
    else:
        pts = 0
        reasons.append("Weak 15M volume confirmation")
    components["15M RVOL"] = pts
    score += pts

    penalty = 0
    if pd.notna(m15.get("RSI_14", np.nan)) and m15["RSI_14"] > 75:
        penalty += 5
        reasons.append("Penalty: 15M RSI extended above 75")
    if pd.notna(m15.get("Distance_From_VWAP_%", np.nan)) and m15["Distance_From_VWAP_%"] > 2.5:
        penalty += 5
        reasons.append("Penalty: price extended above VWAP")
    if pd.notna(m15.get("Distance_From_EMA21_%", np.nan)) and m15["Distance_From_EMA21_%"] > 2.0:
        penalty += 5
        reasons.append("Penalty: price extended above 21 EMA")

    components["Extension Penalty"] = -penalty
    score -= penalty

    return int(max(score, 0)), components, reasons


def classify_intraday_execution(candidate_tier, entry_score):
    """
    Dynamic intraday state.
    Daily candidate tier should be fixed for the day.
    Intraday state can change during trading hours.
    """
    if candidate_tier == "No Trade":
        return "NO ACTION", "No daily candidate."

    if candidate_tier == "Tier A Candidate":
        if entry_score >= 40:
            return "ACTIVE ENTRY", "Tier A daily candidate with strong intraday confirmation."
        if entry_score >= 25:
            return "WAIT", "Tier A daily candidate, but entry timing is not fully confirmed."
        return "INVALIDATED / WEAK INTRADAY", "Tier A daily candidate, but intraday structure is weak."

    if candidate_tier == "Tier B Candidate":
        if entry_score >= 35:
            return "ACTIVE ENTRY", "Tier B daily candidate with strong intraday confirmation."
        if entry_score >= 20:
            return "WAIT", "Tier B daily candidate, but entry timing is still developing."
        return "INVALIDATED / WEAK INTRADAY", "Tier B daily candidate, but intraday structure is weak."

    if candidate_tier == "Tier C Candidate":
        if entry_score >= 40:
            return "WATCH ACTIVE", "Tier C candidate has strong intraday improvement, but remains lower conviction."
        return "WATCH", "Tier C candidate only. Monitor, do not force entry."

    return "NO ACTION", "No execution state available."


def preferred_execution(candidate_tier, intraday_state):
    if intraday_state == "ACTIVE ENTRY" and candidate_tier == "Tier A Candidate":
        return "Stock swing / ITM call / 30–45 DTE"
    if intraday_state == "ACTIVE ENTRY" and candidate_tier == "Tier B Candidate":
        return "Starter stock position / smaller ITM call / 45–60 DTE"
    if candidate_tier == "Tier C Candidate":
        return "Watchlist / alert / very small starter only"
    if intraday_state == "WAIT":
        return "No entry yet; wait for intraday confirmation"
    return "No position"


def calculate_stock_stop(df, direction="CALL"):
    if df.empty or len(df) < 20:
        return np.nan

    last = df.iloc[-1]
    atr = last["ATR_14"]

    if pd.isna(atr):
        return np.nan

    if direction == "CALL":
        return float(min(last["EMA_20"], last["Close"] - 1.5 * atr))

    return np.nan


def swing_risk_box(account_size, risk_pct, option_price, stop_loss_pct):
    risk_dollars = account_size * risk_pct / 100
    risk_per_contract = option_price * 100 * stop_loss_pct / 100
    contracts = 0 if risk_per_contract <= 0 else int(risk_dollars // risk_per_contract)
    max_premium = contracts * option_price * 100
    return risk_dollars, risk_per_contract, contracts, max_premium


def evaluate_daily_candidate(symbol, daily_df, spy_daily, qqq_daily, vix_daily, breadth):
    daily_df = add_daily_indicators(daily_df) if not daily_df.empty and "EMA_20" not in daily_df.columns else daily_df
    spy_daily = add_daily_indicators(spy_daily) if not spy_daily.empty and "EMA_20" not in spy_daily.columns else spy_daily
    qqq_daily = add_daily_indicators(qqq_daily) if not qqq_daily.empty and "EMA_20" not in qqq_daily.columns else qqq_daily
    vix_daily = add_daily_indicators(vix_daily) if not vix_daily.empty and "EMA_20" not in vix_daily.columns else vix_daily

    if daily_df.empty:
        return {"Symbol": symbol, "Daily Candidate Tier": "DATA ERROR", "Daily Candidate Reason": "No daily data."}

    current_price = float(daily_df.iloc[-1]["Close"])
    rvol = float(daily_df.iloc[-1]["RVOL"]) if pd.notna(daily_df.iloc[-1].get("RVOL", np.nan)) else np.nan

    rs_score, rs_label = calc_relative_strength(daily_df, spy_daily)
    market_env, market_score, market_reasons = classify_market_environment(spy_daily, qqq_daily, vix_daily, breadth)
    trend_label, trend_score, trend_reasons = classify_daily_trend(daily_df, rs_score)
    setup_label, setup_score, setup_reasons = classify_daily_setup(daily_df)
    persistence_label, persistence_score, persistence_reasons = classify_daily_persistence(daily_df)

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
        rs_score=rs_score,
        trend_score=trend_score,
        setup_score=setup_score,
        persistence_score=persistence_score,
    )

    candidate_tier, candidate_reason = classify_daily_candidate_tier(daily_score, daily_state)

    return {
        "Symbol": symbol,
        "Close": current_price,
        "Market Environment": market_env,
        "Market Score": market_score,
        "Breadth": breadth,
        "Daily Trend": trend_label,
        "Trend Score": trend_score,
        "Daily Setup": setup_label,
        "Setup Score": setup_score,
        "Persistence": persistence_label,
        "Persistence Score": persistence_score,
        "Daily State": daily_state,
        "Daily Reason": daily_reason,
        "Daily Quality Score": daily_score,
        "Daily Components": daily_components,
        "Daily Candidate Tier": candidate_tier,
        "Daily Candidate Reason": candidate_reason,
        "RS vs SPY": rs_score,
        "RS Label": rs_label,
        "RVOL": rvol,
        "Market Reasons": market_reasons,
        "Trend Reasons": trend_reasons,
        "Setup Reasons": setup_reasons,
        "Persistence Reasons": persistence_reasons,
    }


def evaluate_intraday_execution(symbol, candidate_result, df_1h, df_15m, daily_df, account_size=10000, risk_pct=1.0, option_price=8.0, stop_loss_pct=35.0):
    df_1h = add_intraday_indicators(df_1h) if not df_1h.empty and "EMA_21" not in df_1h.columns else df_1h
    df_15m = add_intraday_indicators(df_15m) if not df_15m.empty and "EMA_21" not in df_15m.columns else df_15m

    candidate_tier = candidate_result.get("Daily Candidate Tier", "No Trade")
    entry_score, entry_components, entry_reasons = score_entry_timing(df_1h, df_15m)
    intraday_state, intraday_reason = classify_intraday_execution(candidate_tier, entry_score)
    execution = preferred_execution(candidate_tier, intraday_state)

    stop_price = calculate_stock_stop(daily_df, "CALL")
    risk_dollars, risk_per_contract, contracts, max_premium = swing_risk_box(account_size, risk_pct, option_price, stop_loss_pct)

    result = dict(candidate_result)
    result.update({
        "Entry Timing Score": entry_score,
        "Entry Components": entry_components,
        "Entry Reasons": entry_reasons,
        "Intraday State": intraday_state,
        "Intraday Reason": intraday_reason,
        "Preferred Execution": execution,
        "Stop Price": stop_price,
        "Contracts": contracts,
        "Risk Dollars": risk_dollars,
        "Risk Per Contract": risk_per_contract,
        "Max Premium": max_premium,
    })

    return result
