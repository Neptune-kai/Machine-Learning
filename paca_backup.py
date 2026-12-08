#!/usr/bin/env python3
"""
paca.py - genetic-algorithm trading bot for Alpaca (paper-first).

WHAT EVOLVES
  Each genome (individual) is 25 numbers:
    * 20 signal weights in [-1, 1]  (one per algo; negative = contrarian)
    * entry_thr   : minimum blended score to enter
    * stop        : stop-loss fraction
    * take_profit : take-profit fraction
    * horizon     : max bars to hold (5-min bars, forced flat at session end)
    * choppy_pen  : extra threshold added when the symbol is in a CHOPPY regime

HOW IT TRAINS (no leakage)
  Sessions are split by DATE into four consecutive segments:
    ML    (25%) : fits the 4 sklearn base models (their signals are only ever
                  used on LATER data, so they are genuinely out-of-sample)
    TRAIN (40%) : the GA evolves on this. Fitness = mean fold Sharpe - 0.5*std
                  across 3 time folds (rewards stability), minus a sparsity
                  penalty, with a hard penalty for too few trades.
    VAL   (17.5%): picks the champion across generations + early stopping
    TEST  (17.5%): touched once at the end, plus a "random genome" baseline
  Backtest rules: signal at bar close -> enter next bar OPEN, intrabar
  stop/take-profit (stop wins ties), costs both sides, no overnight holds,
  one position per symbol, at most `max_positions` trades counted per day.

USAGE
  python paca.py train                      # fetch data, evolve, save champion
  python paca.py train --warm-start         # seed from previous champion
  python paca.py train --synthetic          # smoke test, no API keys needed
  python paca.py status                     # show champion + metrics
  python paca.py trade --once               # one live pass (paper)
  python paca.py trade                      # loop every 5 minutes
  Retrain nightly after the close (cron) with:  train --warm-start
"""
import os
import sys
import json
<<<<<<< HEAD
import time
import argparse
import warnings
from dataclasses import dataclass, asdict
=======
>>>>>>> 621e79aea8b8a569e9a13bd10ff44493e3a9f3ec
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
<<<<<<< HEAD
import joblib
=======
from dotenv import load_dotenv

from sklearn.linear_model import Ridge, RidgeCV
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import RobustScaler
from sklearn.pipeline import make_pipeline
>>>>>>> 621e79aea8b8a569e9a13bd10ff44493e3a9f3ec

warnings.filterwarnings("ignore")

<<<<<<< HEAD
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass
=======
# 1. Load Credentials
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ENV_PATH = os.path.join(SCRIPT_DIR, ".env")
load_dotenv(dotenv_path=ENV_PATH, override=True)
>>>>>>> 621e79aea8b8a569e9a13bd10ff44493e3a9f3ec

try:
    from numba import njit
except ImportError:  # pure-python fallback is slower but identical
    njit = None

# --------------------------------------------------------------------------
# Config / constants
# --------------------------------------------------------------------------
API_KEY = os.getenv("ALPACA_API_KEY")
SECRET_KEY = os.getenv("ALPACA_SECRET_KEY")
BASE_URL = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")
IS_PAPER = "paper" in BASE_URL.lower()

<<<<<<< HEAD
CHAMPION_PATH = "ga_champion.json"
ML_PATH = "ga_ml_models.joblib"
HISTORY_PATH = "ga_history.csv"
LIVE_STATE_PATH = "ga_live_trades.json"
LIVE_CLOSED_PATH = "ga_live_closed.json"

=======
# 2. File & Universe Configuration
META_MODEL_PATH = os.path.join(SCRIPT_DIR, "meta_ensemble.joblib")
ALGO_STATS_PATH = os.path.join(SCRIPT_DIR, "algo_leaderboard.json")

FEATURES = [
    "return_1", "return_3", "return_6", "return_12",
    "hl_spread", "oc_change", "vol_ratio", "vwap_dist",
    "volatility_12", "rsi_14", "ema_diff", "macd_hist", "bb_zscore"
]

>>>>>>> 621e79aea8b8a569e9a13bd10ff44493e3a9f3ec
WATCHLIST = [
    "SPY", "QQQ", "AAPL", "MSFT", "NVDA", "AMD", "META", "AMZN", "GOOGL", "TSLA",
    "NFLX", "CRM", "ADBE", "INTC", "QCOM", "AVGO", "MU", "ARM", "PLTR", "SNOW",
    "NET", "CRWD", "ZS", "PANW", "DDOG", "UBER", "ABNB", "SHOP", "SQ", "PYPL",
    "COIN", "HOOD", "SOFI", "MARA", "RIOT", "CLSK", "JPM", "BAC", "GS", "MS",
    "XOM", "CVX", "OXY", "DIS", "NKE", "SBUX", "MCD", "WMT", "COST", "TGT",
    "BA", "CAT", "GE", "F", "GM", "RIVN", "LCID", "NIO", "JOBY", "ACHR", "CCL", "NCLH",
]

TECH_ALGOS = [
    "algo_01_sma_cross", "algo_02_bollinger_rev", "algo_03_vwap_reversion",
    "algo_04_atr_breakout", "algo_05_donchian_channel", "algo_06_bb_breakout",
    "algo_07_stoch_osc", "algo_08_rsi_momentum", "algo_09_ema_cross",
    "algo_10_ema_ribbon", "algo_11_macd_surge", "algo_12_volume_climax",
    "algo_13_obv_trend", "algo_14_keltner_squeeze", "algo_15_williams_r",
    "algo_16_gap_fade",
]
ML_KEYS = ["ridge", "rf", "gb", "mlp"]
ML_ALGOS = ["algo_17_ridge_ml", "algo_18_random_forest_ml",
            "algo_19_grad_boost_ml", "algo_20_neural_net_ml"]
ALGO_NAMES = TECH_ALGOS + ML_ALGOS
N_W = len(ALGO_NAMES)  # 20

<<<<<<< HEAD
PARAM_BOUNDS = {
    "entry_thr": (0.02, 0.60),
    "stop": (0.003, 0.03),
    "take_profit": (0.004, 0.06),
    "horizon": (3, 24),
    "choppy_pen": (0.0, 0.40),
}
PARAM_NAMES = list(PARAM_BOUNDS.keys())
LO = np.array([-1.0] * N_W + [PARAM_BOUNDS[k][0] for k in PARAM_NAMES], dtype=np.float64)
HI = np.array([1.0] * N_W + [PARAM_BOUNDS[k][1] for k in PARAM_NAMES], dtype=np.float64)
GENOME_LEN = N_W + len(PARAM_NAMES)

BAR_MIN = 5
BIG = 10_000_000  # per-symbol offset so positions never collide across symbols


@dataclass
class Cfg:
    pop: int = 120
    gens: int = 60
    elite: int = 3
    tourn: int = 3
    p_cross: float = 0.9
    p_mut: float = 0.12
    immigrants: float = 0.08
    patience: int = 15
    cost_bps: float = 6.0       # per side
    max_positions: int = 10
    min_bod: int = 6            # no entries in first 6 bars of a session
    hmax: int = 24
    sparsity_pen: float = 0.02  # per active weight
    seed: int = 42
    days: int = 120
    n_symbols: int = 40
    use_ml: bool = True


def decode(g):
    g = np.asarray(g, dtype=np.float64)
    d = {"weights": g[:N_W].copy()}
    for i, k in enumerate(PARAM_NAMES):
        d[k] = float(g[N_W + i])
    d["horizon"] = int(round(d["horizon"]))
    return d


# --------------------------------------------------------------------------
# JSON helpers
# --------------------------------------------------------------------------
def load_json(path, default):
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                return json.load(f)
        except Exception:
            return default
    return default


def save_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=float)


def retry(fn, tries=4, base=1.5, label="API call"):
    """Retry READ calls on transient network errors (never use for order submission)."""
    for i in range(tries):
        try:
            return fn()
        except Exception as e:
            if i == tries - 1:
                raise
            wait = base * (2 ** i)
            print(f"  {label} failed ({type(e).__name__}); retry {i + 1}/{tries - 1} in {wait:.1f}s")
            time.sleep(wait)


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------
def prep_bars(df):
    """Normalise columns, keep regular session only, add ET date."""
    if df is None or len(df) == 0:
        return pd.DataFrame()
    df = df.copy()
    ts = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert("America/New_York")
    mins = ts.dt.hour * 60 + ts.dt.minute
    keep = (mins >= 570) & (mins < 960)
    df = df.loc[keep].copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    df["date"] = ts.loc[keep].dt.date.values
    return df.sort_values(["symbol", "timestamp"]).reset_index(drop=True)


def synthetic_bars(symbols, days_back, seed=0):
    """Random-walk bars (weak momentum) just to exercise the pipeline."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(end=pd.Timestamp.now().normalize(), periods=max(30, int(days_back * 5 / 7)))
    rows = []
    for sym in symbols:
        price = 100 * rng.uniform(0.5, 3.0)
        for d in days:
            idx = pd.date_range(d.strftime("%Y-%m-%d") + " 09:30", periods=78, freq="5min", tz="America/New_York")
            r = rng.normal(0, 0.0015, 78)
            r[1:] += 0.05 * r[:-1]
            close = price * np.exp(np.cumsum(r))
            open_ = np.r_[price, close[:-1]]
            high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.0005, 78)))
            low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.0005, 78)))
            vol = rng.lognormal(10, 0.6, 78)
            price = close[-1]
            rows.append(pd.DataFrame({
                "timestamp": idx.tz_convert("UTC"), "symbol": sym, "open": open_,
                "high": high, "low": low, "close": close, "volume": vol}))
    return pd.concat(rows, ignore_index=True)


def fetch_bars(symbols, days_back, refresh=False, synthetic=False, use_cache=True):
    if synthetic:
        return prep_bars(synthetic_bars(symbols, days_back))
    cache = f"ga_bars_cache_{days_back}d_{len(symbols)}s.pkl"
    if use_cache and not refresh and os.path.exists(cache):
        if time.time() - os.path.getmtime(cache) < 12 * 3600:
            print(f"Using cached bars ({cache}); pass --refresh-data to refetch.")
            return pd.read_pickle(cache)

    from alpaca.data.historical import StockHistoricalDataClient
    from alpaca.data.requests import StockBarsRequest
    from alpaca.data.timeframe import TimeFrame, TimeFrameUnit
    from alpaca.data.enums import DataFeed

    client = StockHistoricalDataClient(API_KEY, SECRET_KEY)
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days_back)
    frames = []
    for i in range(0, len(symbols), 15):
        chunk = symbols[i:i + 15]
        req = StockBarsRequest(symbol_or_symbols=chunk,
                               timeframe=TimeFrame(BAR_MIN, TimeFrameUnit.Minute),
                               start=start, end=end, feed=DataFeed.IEX)
        b = retry(lambda: client.get_stock_bars(req).df, label="bars request")
        if not b.empty:
            frames.append(b.reset_index())
        print(f"  fetched {min(i + 15, len(symbols))}/{len(symbols)} symbols")
    if not frames:
        return pd.DataFrame()
    df = prep_bars(pd.concat(frames, ignore_index=True))
    if use_cache:
        df.to_pickle(cache)
    return df


# --------------------------------------------------------------------------
# Features & signals (per symbol, all causal; targets stay inside the session)
# --------------------------------------------------------------------------
def compute_symbol_frame(g):
    g = g.sort_values("timestamp").reset_index(drop=True)
    c, h, l, v = g["close"], g["high"], g["low"], g["volume"]
    bod = g.groupby("date").cumcount().values
    cnt = g.groupby("date")["close"].transform("size").values
    remaining = cnt - bod - 1
    first = pd.Series(bod == 0)

    ret_1 = c.pct_change(1).fillna(0).where(~first, 0.0)
    ret_3 = c.pct_change(3).fillna(0)
    ret_12 = c.pct_change(12).fillna(0)
    vol_ratio = (v / (v.rolling(20).mean() + 1e-9)).fillna(1.0)

    sma_10, sma_30 = c.rolling(10).mean(), c.rolling(30).mean()
    ema_9, ema_21, ema_50 = c.ewm(span=9).mean(), c.ewm(span=21).mean(), c.ewm(span=50).mean()

    delta = c.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean() + 1e-9
    rsi = 100 - (100 / (1 + gain / loss))

    std_20 = c.rolling(20).std() + 1e-9
    bb_z = (c - c.rolling(20).mean()) / std_20
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean() + 1e-9
    vwap = (c * v).rolling(24).sum() / (v.rolling(24).sum() + 1e-9)

    macd = c.ewm(span=12).mean() - c.ewm(span=26).mean()
    macd_sig = macd.ewm(span=9).mean()
    low_14, high_14 = l.rolling(14).min(), h.rolling(14).max()
    stoch = (c - low_14) / (high_14 - low_14 + 1e-9)
    will_r = (high_14 - c) / (high_14 - low_14 + 1e-9)
    obv_slope = (np.sign(c.diff()).fillna(0) * v).rolling(10).mean() / (v.rolling(20).mean() + 1e-9)

    X_ml = pd.DataFrame({
        "ret_1": ret_1, "ret_3": ret_3, "ret_12": ret_12, "vol_ratio": vol_ratio,
        "rsi": (rsi - 50) / 50, "bb_z": bb_z, "atr_pct": atr / (c + 1e-9),
        "macd_diff": (macd - macd_sig) / (atr + 1e-9),
    }).replace([np.inf, -np.inf], 0).fillna(0)

    atr_pct = atr / c
    sig = {
        "algo_01_sma_cross": np.tanh((sma_10 - sma_30) / atr),
        "algo_02_bollinger_rev": np.tanh(-bb_z * 0.8),
        "algo_03_vwap_reversion": np.tanh((vwap - c) / atr),
        "algo_04_atr_breakout": pd.Series(np.where(ret_1 > atr_pct, 1.0, np.where(ret_1 < -atr_pct, -1.0, 0.0))),
        "algo_05_donchian_channel": np.tanh((c - (high_14 + low_14) / 2) / atr),
        "algo_06_bb_breakout": pd.Series(np.where(bb_z > 1.5, 1.0, np.where(bb_z < -1.5, -1.0, 0.0))),
        "algo_07_stoch_osc": np.tanh((0.5 - stoch) * 2.0),
        "algo_08_rsi_momentum": np.tanh((rsi - 50) / 20.0),
        "algo_09_ema_cross": np.tanh((ema_9 - ema_21) / atr),
        "algo_10_ema_ribbon": np.tanh(((ema_9 - ema_21) + (ema_21 - ema_50)) / (2 * atr)),
        "algo_11_macd_surge": np.tanh((macd - macd_sig) / atr),
        "algo_12_volume_climax": np.tanh(np.sign(ret_1) * np.maximum(0, vol_ratio - 1.5)),
        "algo_13_obv_trend": np.tanh(obv_slope),
        "algo_14_keltner_squeeze": np.tanh((c - ema_21) / (1.5 * atr)),
        "algo_15_williams_r": np.tanh((will_r - 0.5) * 2.0),
        "algo_16_gap_fade": np.tanh(-ret_3 * 25.0),
    }
    tech = pd.DataFrame(sig)[TECH_ALGOS].replace([np.inf, -np.inf], 0).fillna(0).clip(-1, 1)

    choppy = ((ema_9 - ema_50).abs() / atr <= 1.2).values
    fwd = g.groupby("date")["close"].shift(-6)
    target = ((fwd - c) / (c + 1e-9)).values  # NaN when it would cross the close

    return {
        "g": g, "X_ml": X_ml, "tech": tech.values.astype(np.float32),
        "choppy": choppy, "bod": bod, "remaining": remaining, "target": target,
        "o": g["open"].values.astype(np.float64), "h": h.values.astype(np.float64),
        "l": l.values.astype(np.float64), "c": c.values.astype(np.float64),
    }


def ml_signals(bundle, X_ml):
    n = len(X_ml)
    out = np.zeros((n, 4), dtype=np.float32)
    if bundle is None:
        return out
    for j, k in enumerate(ML_KEYS):
        pred = bundle["models"][k].predict(X_ml)
        out[:, j] = np.tanh(pred / (2.0 * bundle["scales"][k]))
    return out


def train_ml(frames, d_ml_end, d_scale_end):
    """Fit base models on dates < d_ml_end ONLY. Scale signals using label-free
    predictions on the following (GA-train) days."""
    from sklearn.linear_model import Ridge
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline

    Xs, ys = [], []
    for f in frames:
        m = (f["day"] < d_ml_end) & ~np.isnan(f["target"])
        Xs.append(f["X_ml"][m]); ys.append(f["target"][m])
    X, y = pd.concat(Xs, ignore_index=True), np.concatenate(ys)
    if len(X) > 80_000:
        sel = np.random.default_rng(0).choice(len(X), 80_000, replace=False)
        X, y = X.iloc[sel], y[sel]
    print(f"Fitting 4 base ML models on {len(X):,} rows from the ML segment only...")
    models = {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(X, y),
        "rf": RandomForestRegressor(n_estimators=60, max_depth=6, min_samples_leaf=50,
                                    random_state=42, n_jobs=-1).fit(X, y),
        "gb": GradientBoostingRegressor(n_estimators=60, max_depth=3, learning_rate=0.05,
                                        subsample=0.7, random_state=42).fit(X, y),
        "mlp": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=150,
                                                            random_state=42)).fit(X, y),
    }
    Xr = pd.concat([f["X_ml"][(f["day"] >= d_ml_end) & (f["day"] < d_scale_end)] for f in frames],
                   ignore_index=True)
    scales = {k: float(np.std(m.predict(Xr)) + 1e-9) for k, m in models.items()}
    return {"models": models, "scales": scales, "trained_at": datetime.now(timezone.utc).isoformat()}


# --------------------------------------------------------------------------
# Backtest engine (vectorised path evaluation)
# --------------------------------------------------------------------------
def build_paths(o, h, l, c, day, hmax):
    """For every bar t: entry = open[t+1]; paths of low/high/close of bars t+1..t+hmax
    relative to entry, restricted to the same session (NaN beyond; closes carry forward)."""
    n = len(c)
    low = np.full((n, hmax), np.nan, np.float32)
    high = np.full((n, hmax), np.nan, np.float32)
    close = np.full((n, hmax), np.nan, np.float32)
    entry = np.full(n, np.nan)
    valid1 = np.zeros(n, bool)
    if n < 3:
        return entry, valid1, low, high, close
    entry[:-1] = o[1:]
    valid1[:-1] = day[1:] == day[:-1]
    carry = np.full(n, np.nan)
    for k in range(1, hmax + 1):
        if k >= n:
            close[:, k - 1] = carry
            continue
        v = np.zeros(n, bool)
        v[:n - k] = day[k:] == day[:-k]
        v &= valid1
        lk = np.full(n, np.nan); hk = np.full(n, np.nan); ck = np.full(n, np.nan)
        lk[:n - k] = l[k:]; hk[:n - k] = h[k:]; ck[:n - k] = c[k:]
        low[:, k - 1] = np.where(v, lk / entry - 1, np.nan)
        high[:, k - 1] = np.where(v, hk / entry - 1, np.nan)
        carry = np.where(v, ck / entry - 1, carry)
        close[:, k - 1] = carry
    return entry, valid1, low, high, close
=======
# ==========================================
# PART A: TECHNICAL INDICATORS & DATA
# ==========================================
def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values("timestamp").copy()
    close = df["close"]

    df["return_1"] = close.pct_change(1)
    df["return_3"] = close.pct_change(3)
    df["return_6"] = close.pct_change(6)
    df["return_12"] = close.pct_change(12)
    df["hl_spread"] = (df["high"] - df["low"]) / close
    df["oc_change"] = (close - df["open"]) / df["open"]
    df["vol_ratio"] = df["volume"] / (df["volume"].rolling(12).mean() + 1e-6)
    df["volatility_12"] = df["return_1"].rolling(12).std()

    # Intraday VWAP distance
    typical_price = (df["high"] + df["low"] + close) / 3.0
    cum_vp = (typical_price * df["volume"]).rolling(24, min_periods=1).sum()
    cum_vol = df["volume"].rolling(24, min_periods=1).sum() + 1e-6
    vwap = cum_vp / cum_vol
    df["vwap_dist"] = (close - vwap) / vwap

    # RSI-14
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean() + 1e-6
    rs = gain / loss
    df["rsi_14"] = 100.0 - (100.0 / (1.0 + rs))

    # EMA 9 vs EMA 21
    ema_9 = close.ewm(span=9, adjust=False).mean()
    ema_21 = close.ewm(span=21, adjust=False).mean()
    df["ema_diff"] = (ema_9 - ema_21) / ema_21

    # MACD Histogram
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd = ema_12 - ema_26
    signal_line = macd.ewm(span=9, adjust=False).mean()
    df["macd_hist"] = (macd - signal_line) / close

    # Bollinger Band Z-Score (20-bar)
    sma_20 = close.rolling(20).mean()
    std_20 = close.rolling(20).std() + 1e-6
    df["bb_zscore"] = (close - sma_20) / std_20

    # Rolling 24-bar high pullback
    rolling_high = df["high"].rolling(24, min_periods=1).max()
    df["drop_from_high"] = (close - rolling_high) / rolling_high
    return df


def fetch_historical_bars(symbols: list[str], days_back: int = 21) -> pd.DataFrame:
    end_dt = datetime.now(timezone.utc)
    start_dt = end_dt - timedelta(days=days_back)

    req = StockBarsRequest(
        symbol_or_symbols=symbols,
        timeframe=TimeFrame(5, TimeFrameUnit.Minute),
        start=start_dt,
        end=end_dt,
        feed=DataFeed.IEX,
    )
    bars_df = data_client.get_stock_bars(req).df.reset_index()
    bars_df["timestamp"] = pd.to_datetime(bars_df["timestamp"], utc=True)

    times = bars_df["timestamp"].dt.time
    rth_start = datetime.strptime("14:30:00", "%H:%M:%S").time()
    rth_end = datetime.strptime("21:00:00", "%H:%M:%S").time()
    bars_df = bars_df[(times >= rth_start) & (times < rth_end)].copy()
    bars_df["trade_date"] = bars_df["timestamp"].dt.date
    return bars_df


# ==========================================
# PART B: 20 DISTINCT TRADING ALGORITHMS
# ==========================================
def generate_20_algo_signals(df: pd.DataFrame, ml_models: dict) -> pd.DataFrame:
    """
    Computes continuous directional signals (-1.0 to +1.0) for all 20 trading algorithms.
    Positive = Bullish / Buy signal; Negative = Bearish / Sell signal.
    """
    s = pd.DataFrame(index=df.index)

    # 1. Fast Momentum
    s["algo_01_fast_momentum"] = np.tanh((df["return_1"] + df["return_3"]) * 150)

    # 2. Trend Continuation
    s["algo_02_trend_continuation"] = np.tanh((df["return_6"] + df["return_12"]) * 80)

    # 3. VWAP Mean Reversion
    s["algo_03_vwap_reversion"] = np.tanh(-df["vwap_dist"] * 200)

    # 4. VWAP Volume Breakout
    s["algo_04_vwap_breakout"] = np.where(
        (df["vwap_dist"] > 0) & (df["vol_ratio"] > 1.3),
        np.tanh(df["vwap_dist"] * df["vol_ratio"] * 150),
        -0.2
    )

    # 5. Bollinger Squeeze Expansion
    s["algo_05_bollinger_squeeze"] = np.where(
        df["volatility_12"] < df["volatility_12"].median(),
        np.tanh(df["return_1"] * 250),
        0.0
    )

    # 6. Upper Bollinger Breakout
    s["algo_06_bb_breakout"] = np.tanh((df["bb_zscore"] - 1.0) * 0.8)

    # 7. Oversold RSI Bounce
    s["algo_07_rsi_oversold"] = np.tanh((35.0 - df["rsi_14"]) / 15.0)

    # 8. RSI Momentum Thrust
    s["algo_08_rsi_momentum"] = np.tanh((df["rsi_14"] - 55.0) / 15.0)

    # 9. EMA 9/21 Crossover
    s["algo_09_ema_cross"] = np.tanh(df["ema_diff"] * 300)

    # 10. EMA Ribbon Trend + Volume
    s["algo_10_ema_ribbon"] = np.tanh(df["ema_diff"] * 200 + (df["vol_ratio"] - 1.0) * 0.3)

    # 11. MACD Histogram Surge
    s["algo_11_macd_surge"] = np.tanh(df["macd_hist"] * 500)

    # 12. Volume Climax Breakout
    s["algo_12_volume_climax"] = np.tanh((df["vol_ratio"] - 1.5) * np.sign(df["oc_change"]) * 0.8)

    # 13. Rolling High Breakout
    s["algo_13_high_breakout"] = np.where(df["drop_from_high"] >= -0.001, 0.8, -0.2)

    # 14. Shallow Pullback in Uptrend
    s["algo_14_shallow_pullback"] = np.where(
        (df["ema_diff"] > 0) & (df["drop_from_high"].between(-0.008, -0.001)),
        0.85,
        -0.1
    )

    # 15. Volatility Expansion Directional
    s["algo_15_vol_expansion"] = np.tanh(df["hl_spread"] * np.sign(df["oc_change"]) * 120)

    # 16. Mean-Reverting Sharp Drop Fade
    s["algo_16_gap_fade"] = np.where(df["return_3"] < -0.008, 0.9, np.tanh(-df["return_3"] * 50))

    # 17–20. Machine Learning Sub-Models (scaled to [-1, 1])
    X = df[FEATURES]
    s["algo_17_ridge_ml"] = np.tanh(ml_models["ridge"].predict(X) * 400)
    s["algo_18_random_forest_ml"] = np.tanh(ml_models["rf"].predict(X) * 400)
    s["algo_19_grad_boost_ml"] = np.tanh(ml_models["gbr"].predict(X) * 400)
    s["algo_20_neural_net_ml"] = np.tanh(ml_models["mlp"].predict(X) * 400)

    return s


# ==========================================
# PART C: META-LEARNER TRAINING & EVALUATION
# ==========================================
def train_20_algo_meta_learner(raw_df: pd.DataFrame):
    chunks = []
    for (_, _), group in raw_df.groupby(["symbol", "trade_date"]):
        if len(group) < 25:
            continue
        feat_df = compute_features(group)
        feat_df["target_return"] = feat_df["close"].pct_change(3).shift(-3)
        chunks.append(feat_df.dropna())

    full_df = pd.concat(chunks, ignore_index=True).sort_values("timestamp")
    split_idx = int(len(full_df) * 0.65)
    base_train_df = full_df.iloc[:split_idx]
    meta_train_df = full_df.iloc[split_idx:]

    print(f"Training 4 base ML algorithms on {len(base_train_df):,} bars...")
    ml_models = {
        "ridge": make_pipeline(RobustScaler(), Ridge(alpha=10.0)),
        "rf": RandomForestRegressor(n_estimators=60, max_depth=6, random_state=42, n_jobs=-1),
        "gbr": HistGradientBoostingRegressor(max_iter=80, max_depth=4, random_state=42),
        "mlp": make_pipeline(RobustScaler(), MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=150, random_state=42)),
    }

    for name, mdl in ml_models.items():
        mdl.fit(base_train_df[FEATURES], base_train_df["target_return"])
>>>>>>> 621e79aea8b8a569e9a13bd10ff44493e3a9f3ec

    print("Evaluating all 20 trading algorithms on out-of-sample market data...")
    algo_signals = generate_20_algo_signals(meta_train_df, ml_models)
    y_future = meta_train_df["target_return"].values

<<<<<<< HEAD
def _greedy_py(pos, ext):
    n = len(pos)
    keep = np.zeros(n, np.bool_)
    busy = -1
    for i in range(n):
        if pos[i] >= busy:
            keep[i] = True
            busy = pos[i] + ext[i]
    return keep


_greedy = njit(cache=True)(_greedy_py) if njit else _greedy_py


@dataclass
class Segment:
    name: str
    S: np.ndarray
    choppy: np.ndarray
    day: np.ndarray
    pos: np.ndarray
    low: np.ndarray
    high: np.ndarray
    close: np.ndarray
    n_days: int


def build_segments(frames, ml_bundle, cfg, bounds):
    """bounds: dict name -> (day_start, day_end)."""
    parts = {k: [] for k in ["S", "choppy", "day", "pos", "low", "high", "close"]}
    for sid, f in enumerate(frames):
        n = len(f["c"])
        S = np.hstack([f["tech"], ml_signals(ml_bundle, f["X_ml"])]).astype(np.float32)
        entry, valid1, low, high, close = build_paths(f["o"], f["h"], f["l"], f["c"], f["day"], cfg.hmax)
        ok = valid1 & (f["bod"] >= cfg.min_bod) & (f["remaining"] >= 3) & np.isfinite(entry)
        parts["S"].append(S[ok]); parts["choppy"].append(f["choppy"][ok]); parts["day"].append(f["day"][ok])
        parts["pos"].append((sid * BIG + np.arange(n, dtype=np.int64))[ok])
        parts["low"].append(low[ok]); parts["high"].append(high[ok]); parts["close"].append(close[ok])
    cat = {k: np.concatenate(v) for k, v in parts.items()}
    segs = {}
    for name, (a, b) in bounds.items():
        m = (cat["day"] >= a) & (cat["day"] < b)
        segs[name] = Segment(name, cat["S"][m], cat["choppy"][m], cat["day"][m] - a, cat["pos"][m],
                             cat["low"][m], cat["high"][m], cat["close"][m], b - a)
    return segs


def run_strategy(g, seg, cfg):
    """Returns (day, score, net_return) of trades actually taken."""
    p = decode(g)
    w = p["weights"]
    denom = np.abs(w).sum()
    empty = (np.zeros(0, np.int64), np.zeros(0), np.zeros(0))
    if denom < 1e-6 or seg.S.shape[0] == 0:
        return empty
    H = int(np.clip(p["horizon"], 1, cfg.hmax))
    score = seg.S @ (w / denom).astype(np.float32)
    thr = p["entry_thr"] + p["choppy_pen"] * seg.choppy
    cand = np.flatnonzero(score > thr)
    if cand.size == 0:
        return empty

    lows, highs = seg.low[cand, :H], seg.high[cand, :H]
    stop_hit, tp_hit = lows <= -p["stop"], highs >= p["take_profit"]
    has_s, has_t = stop_hit.any(1), tp_hit.any(1)
    fs, ft = stop_hit.argmax(1), tp_hit.argmax(1)
    stop_first = has_s & (~has_t | (fs <= ft))   # conservative: stop wins ties
    tp_first = has_t & ~stop_first
    held_ret = np.nan_to_num(seg.close[cand, H - 1].astype(np.float64))
    ret = np.where(stop_first, -p["stop"], np.where(tp_first, p["take_profit"], held_ret))
    ext = np.where(stop_first, fs + 1, np.where(tp_first, ft + 1, H)).astype(np.int64)

    keep = _greedy(seg.pos[cand].astype(np.int64), ext)
    idx = cand[keep]
    day = seg.day[idx].astype(np.int64)
    sc = score[idx].astype(np.float64)
    net = ret[keep] - 2.0 * cfg.cost_bps / 1e4
=======
    # Evaluate individual Sharpe-like return of each of the 20 algorithms
    leaderboard = {}
    for col in algo_signals.columns:
        sig = algo_signals[col].values
        # Simulated return when algorithm votes bullish (> 0.25)
        active_returns = y_future[sig > 0.25]
        if len(active_returns) >= 15:
            sharpe = float(np.mean(active_returns) / (np.std(active_returns) + 1e-6))
            win_rate = float(np.mean(active_returns > 0))
        else:
            sharpe = -1.0
            win_rate = 0.0
        leaderboard[col] = {
            "sharpe": round(sharpe, 4),
            "win_rate": round(win_rate, 4),
            "signals_fired": int(np.sum(sig > 0.25)),
        }

    # Meta-Learner: RidgeCV learns optimal combination weights across all 20 algorithms
    meta_learner = RidgeCV(alphas=[0.1, 1.0, 10.0, 100.0])
    meta_learner.fit(algo_signals, y_future)

    # Save learned weights and leaderboard
    coef_map = dict(zip(algo_signals.columns, [round(float(c), 6) for c in meta_learner.coef_]))
    for algo_name in leaderboard:
        leaderboard[algo_name]["meta_weight"] = coef_map[algo_name]

    ranked = sorted(leaderboard.items(), key=lambda x: x[1]["sharpe"], reverse=True)
    print("\n--- TOP 5 PERFORMING ALGORITHMS (OUT-OF-SAMPLE) ---")
    for name, stats in ranked[:5]:
        print(f"  {name:28s} | Sharpe: {stats['sharpe']:+.3f} | WinRate: {stats['win_rate']*100:.1f}% | Weight: {stats['meta_weight']:+.5f}")

    with open(ALGO_STATS_PATH, "w") as f:
        json.dump(dict(ranked), f, indent=2)

    bundle = {
        "ml_models": ml_models,
        "meta_learner": meta_learner,
        "algo_columns": list(algo_signals.columns),
        "pred_std": float(np.std(meta_learner.predict(algo_signals))) + 1e-6,
    }
    joblib.dump(bundle, META_MODEL_PATH)
    return bundle


# ==========================================
# PART D: LIVE / PAPER ENSEMBLE EXECUTION
# ==========================================
def get_live_ensemble_predictions(symbols: list[str], bundle: dict) -> dict[str, dict]:
    if not symbols:
        return {}

    now = datetime.now(timezone.utc)
    req = StockBarsRequest(
        symbol_or_symbols=symbols,
        timeframe=TimeFrame(5, TimeFrameUnit.Minute),
        start=now - timedelta(hours=18),
        end=now,
        feed=DataFeed.IEX,
    )
    bars_df = data_client.get_stock_bars(req).df
    if bars_df.empty:
        return {}

    bars_df = bars_df.reset_index()
    latest_rows = []
    meta_info = []

    for symbol, group in bars_df.groupby("symbol"):
        if len(group) < 25:
            continue
        feat_df = compute_features(group)
        latest = feat_df.iloc[-1]
        if latest[FEATURES].isna().any():
            continue
        latest_rows.append(feat_df.iloc[[-1]])
        meta_info.append((symbol, float(latest["close"])))

    if not latest_rows:
        return {}

    batch_df = pd.concat(latest_rows, ignore_index=True)
    algo_matrix = generate_20_algo_signals(batch_df, bundle["ml_models"])
    meta_preds = bundle["meta_learner"].predict(algo_matrix[bundle["algo_columns"]])

    results = {}
    for idx, (symbol, price) in enumerate(meta_info):
        algo_votes = algo_matrix.iloc[idx]
        bullish_count = int((algo_votes > 0.25).sum())
        bearish_count = int((algo_votes < -0.25).sum())
        results[symbol] = {
            "meta_pred": float(meta_preds[idx]),
            "price": price,
            "bullish_algos": bullish_count,
            "bearish_algos": bearish_count,
        }
    return results


def run_ensemble_bot(bundle: dict):
    account = trading_client.get_account()
    equity = float(account.equity)
    buying_power = float(account.buying_power)
    print(f"\nAccount #{account.account_number} | Status: {account.status.value} | Equity: ${equity:,.2f} | Buying Power: ${buying_power:,.2f}")

    if account.status != AccountStatus.ACTIVE or account.trading_blocked:
        raise RuntimeError(f"Account {account.account_number} cannot trade (status={account.status.value}).")

    clock = trading_client.get_clock()
    if not clock.is_open:
        print("Market is currently closed. 20-algorithm training & leaderboard update complete.")
        return
>>>>>>> 621e79aea8b8a569e9a13bd10ff44493e3a9f3ec

    # portfolio cap: only the top-K scoring trades per day count
    order = np.lexsort((-sc, day))
    day, sc, net = day[order], sc[order], net[order]
    starts = np.r_[0, np.flatnonzero(np.diff(day)) + 1]
    counts = np.diff(np.r_[starts, len(day)])
    rank = np.arange(len(day)) - np.repeat(starts, counts)
    m = rank < cfg.max_positions
    return day[m], sc[m], net[m]

<<<<<<< HEAD

def _sharpe(x):
    s = x.std()
    return float(x.mean() / s * np.sqrt(252)) if s > 1e-9 else 0.0


def fitness(g, seg, cfg, n_folds=3):
    day, _, net = run_strategy(g, seg, cfg)
    min_trades = max(30, int(0.4 * seg.n_days))
    n = len(net)
    if n < min_trades:
        return -5.0 + n / min_trades
    daily = np.bincount(day, weights=net / cfg.max_positions, minlength=seg.n_days)
    folds = [_sharpe(x) for x in np.array_split(daily, n_folds)]
    fit = float(np.mean(folds) - 0.5 * np.std(folds))
    n_active = int((np.abs(g[:N_W]) > 0.05).sum())
    return fit - cfg.sparsity_pen * n_active


def metrics(g, seg, cfg):
    day, _, net = run_strategy(g, seg, cfg)
    if len(net) == 0:
        return {"sharpe": 0.0, "total_return_pct": 0.0, "trades": 0, "win_rate_pct": 0.0,
                "avg_trade_bps": 0.0, "max_drawdown_pct": 0.0}
    daily = np.bincount(day, weights=net / cfg.max_positions, minlength=seg.n_days)
    eq = np.cumsum(daily)
    dd = float((np.maximum.accumulate(eq) - eq).max())
    return {"sharpe": round(_sharpe(daily), 3), "total_return_pct": round(float(daily.sum() * 100), 2),
            "trades": int(len(net)), "win_rate_pct": round(float((net > 0).mean() * 100), 1),
            "avg_trade_bps": round(float(net.mean() * 1e4), 2), "max_drawdown_pct": round(dd * 100, 2)}


# --------------------------------------------------------------------------
# Genetic algorithm
# --------------------------------------------------------------------------
def random_genome(rng):
    w = rng.uniform(-1, 1, N_W) * (rng.random(N_W) < 0.6)  # start sparse
    p = rng.uniform(LO[N_W:], HI[N_W:])
    return np.r_[w, p]


def tournament(pop, fits, rng, k):
    idx = rng.integers(0, len(pop), k)
    return pop[idx[np.argmax(fits[idx])]]


def crossover(a, b, rng):
    mask = rng.random(GENOME_LEN) < 0.5
    alpha = rng.uniform(-0.25, 1.25, GENOME_LEN)  # BLX-style blend
    blend = alpha * a + (1 - alpha) * b
    child = np.where(mask, blend, a)
    return np.clip(child, LO, HI)


def mutate(g, rng, p_mut, sigma_frac):
    g = g.copy()
    m = rng.random(GENOME_LEN) < p_mut
    g[m] += rng.normal(0, sigma_frac, m.sum()) * (HI - LO)[m]
    zero = (rng.random(N_W) < 0.02)       # occasional hard sparsification
    g[:N_W][zero] = 0.0
    return np.clip(g, LO, HI)


def evolve(train, val, cfg, rng, seeds=None):
    pop = [random_genome(rng) for _ in range(cfg.pop)]
    if seeds:
        for i, s in enumerate(seeds[:cfg.pop]):
            pop[i] = np.clip(np.asarray(s, float), LO, HI)
    pop = np.array(pop)

    best_val, best_g, stale = -1e9, None, 0
    hist = []
    for gen in range(cfg.gens):
        fits = np.array([fitness(g, train, cfg, 3) for g in pop])
        order = np.argsort(-fits)
        pop, fits = pop[order], fits[order]

        # validation picks the champion (top-5 each generation)
        improved = False
        for g in pop[:5]:
            vf = fitness(g, val, cfg, 2)
            if vf > best_val:
                best_val, best_g, improved = vf, g.copy(), True
        stale = 0 if improved else stale + 1

        hist.append({"gen": gen, "train_best": fits[0], "train_mean": float(np.mean(fits)),
                     "val_best_so_far": best_val})
        print(f"gen {gen:3d} | train best {fits[0]:+.3f} mean {np.mean(fits):+.3f} | "
              f"val champion {best_val:+.3f} | stale {stale}")
        if stale >= cfg.patience:
            print(f"Early stop: no validation improvement for {cfg.patience} generations.")
            break

        sigma = 0.20 * (1 - 0.7 * gen / max(1, cfg.gens))
        nxt = list(pop[:cfg.elite])
        n_imm = int(cfg.immigrants * cfg.pop)
        while len(nxt) < cfg.pop - n_imm:
            a, b = tournament(pop, fits, rng, cfg.tourn), tournament(pop, fits, rng, cfg.tourn)
            child = crossover(a, b, rng) if rng.random() < cfg.p_cross else a.copy()
            nxt.append(mutate(child, rng, cfg.p_mut, sigma))
        nxt += [random_genome(rng) for _ in range(n_imm)]
        pop = np.array(nxt)
    return best_g, best_val, pd.DataFrame(hist)


# --------------------------------------------------------------------------
# Training entry point
# --------------------------------------------------------------------------
def cmd_train(args):
    cfg = Cfg(pop=args.pop, gens=args.gens, days=args.days, seed=args.seed,
              cost_bps=args.cost_bps, max_positions=args.max_positions,
              n_symbols=args.n_symbols, use_ml=not args.no_ml)
    rng = np.random.default_rng(cfg.seed)
    symbols = WATCHLIST[:cfg.n_symbols]

    print(f"Fetching {cfg.days} days of 5-min bars for {len(symbols)} symbols...")
    df = fetch_bars(symbols, cfg.days, refresh=args.refresh_data, synthetic=args.synthetic)
    if df.empty:
        print("No data returned."); return

    dates = sorted(df["date"].unique())
    n_days = len(dates)
    if n_days < 40:
        print(f"Only {n_days} sessions of data; need >= 40 for a meaningful split."); return
    date2idx = {d: i for i, d in enumerate(dates)}
    d1, d2, d3 = int(n_days * 0.25), int(n_days * 0.65), int(n_days * 0.825)
    bounds = {"train": (d1, d2), "val": (d2, d3), "test": (d3, n_days)}
    print(f"{n_days} sessions -> ML [0,{d1}) | TRAIN [{d1},{d2}) | VAL [{d2},{d3}) | TEST [{d3},{n_days})")

    frames = []
    for sym, g in df.groupby("symbol"):
        if len(g) < 200:
            continue
        f = compute_symbol_frame(g)
        f["day"] = f["g"]["date"].map(date2idx).values.astype(np.int64)
        f["symbol"] = sym
        frames.append(f)
    print(f"Computed signals for {len(frames)} symbols.")

    ml_bundle = None
    if cfg.use_ml:
        ml_bundle = train_ml(frames, d1, d2)
        joblib.dump(ml_bundle, ML_PATH)

    segs = build_segments(frames, ml_bundle, cfg, bounds)
    for k, s in segs.items():
        print(f"  segment {k:5s}: {s.S.shape[0]:,} tradable bars over {s.n_days} sessions")

    seeds = None
    if args.warm_start and os.path.exists(CHAMPION_PATH):
        prev = load_json(CHAMPION_PATH, {})
        if "genome" in prev:
            base = np.array(prev["genome"], float)
            seeds = [base] + [mutate(base, rng, 0.15, 0.05) for _ in range(15)]
            print("Warm start: seeded population from previous champion.")

    print(f"\nEvolving: population {cfg.pop}, up to {cfg.gens} generations "
          f"({'numba' if njit else 'pure python; pip install numba for speed'})\n")
    champ, val_fit, hist = evolve(segs["train"], segs["val"], cfg, rng, seeds)
    hist.to_csv(HISTORY_PATH, index=False)

    tr_m, va_m, te_m = (metrics(champ, segs[k], cfg) for k in ("train", "val", "test"))

    # sanity baseline: how does the champion rank against random genomes on TEST?
    rand_sh = [metrics(random_genome(rng), segs["test"], cfg)["sharpe"] for _ in range(200)]
    pct = float((np.array(rand_sh) < te_m["sharpe"]).mean() * 100)

    print("\n================ CHAMPION ================")
    for name, m in (("TRAIN", tr_m), ("VAL  ", va_m), ("TEST ", te_m)):
        print(f"{name}: Sharpe {m['sharpe']:+6.2f} | Return {m['total_return_pct']:+7.2f}% | "
              f"Trades {m['trades']:5d} | Win {m['win_rate_pct']:5.1f}% | "
              f"Avg {m['avg_trade_bps']:+6.1f} bps | MaxDD {m['max_drawdown_pct']:.2f}%")
    print(f"TEST Sharpe beats {pct:.0f}% of 200 random genomes.")

    d = decode(champ)
    print("\nParams:", {k: (round(v, 4) if isinstance(v, float) else v)
                        for k, v in d.items() if k != "weights"})
    print("Top weights:")
    for i in np.argsort(-np.abs(d["weights"]))[:8]:
        print(f"  {ALGO_NAMES[i]:28s} {d['weights'][i]:+.3f}")

    deployable = bool(va_m["sharpe"] > 0 and te_m["sharpe"] > 0 and te_m["trades"] >= 20 and pct >= 80)
    save_json(CHAMPION_PATH, {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "genome": champ.tolist(),
        "weights": {ALGO_NAMES[i]: float(d["weights"][i]) for i in range(N_W)},
        "params": {k: v for k, v in d.items() if k != "weights"},
        "metrics": {"train": tr_m, "val": va_m, "test": te_m, "test_percentile_vs_random": pct},
        "deployable": deployable,
        "uses_ml": cfg.use_ml,
        "cfg": asdict(cfg),
    })
    print(f"\nSaved {CHAMPION_PATH}. Deployable gate: {'PASS' if deployable else 'FAIL'}"
          " (needs val & test Sharpe > 0, >= 20 test trades, beats 80% of random genomes).")
    if not deployable:
        print("Live trading will refuse this champion unless you pass --force.")


# --------------------------------------------------------------------------
# Live trading
# --------------------------------------------------------------------------
def _flatten(tc, sym):
    from alpaca.trading.requests import GetOrdersRequest
    from alpaca.trading.enums import QueryOrderStatus
    try:
        for o in tc.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN, symbols=[sym])):
            tc.cancel_order_by_id(o.id)
        time.sleep(0.6)
        tc.close_position(sym)
        return True
    except Exception as e:
        print(f"  could not flatten {sym}: {e}")
        return False


def run_once(tc, champ, ml_bundle, args):
    from alpaca.trading.requests import (MarketOrderRequest, TakeProfitRequest, StopLossRequest,
                                         GetOrdersRequest)
    from alpaca.trading.enums import OrderSide, TimeInForce, OrderClass, QueryOrderStatus

    g = np.array(champ["genome"], float)
    p = decode(g)
    cfg = Cfg(**{k: v for k, v in champ["cfg"].items() if k in Cfg.__dataclass_fields__})
    w = p["weights"]
    wn = (w / (np.abs(w).sum() + 1e-9)).astype(np.float32)

    acct = retry(tc.get_account, label="get_account")
    equity, last_eq = float(acct.equity), float(acct.last_equity)
    clock = retry(tc.get_clock, label="get_clock")
    state = load_json(LIVE_STATE_PATH, {})
    positions = {x.symbol: x for x in retry(tc.get_all_positions, label="get_positions")}
    now = datetime.now(timezone.utc)
    mins_to_close = (clock.next_close - clock.timestamp).total_seconds() / 60 if clock.is_open else 0
    print(f"[{now:%H:%M:%S}Z] {'PAPER' if IS_PAPER else 'LIVE'} equity ${equity:,.0f} "
          f"({(equity / last_eq - 1) * 100:+.2f}% today) | market {'open' if clock.is_open else 'closed'}")

    # reconcile: bot-tracked positions that disappeared (stop/TP hit) -> log result
    closed = load_json(LIVE_CLOSED_PATH, [])
    for sym in list(state.keys()):
        if sym in positions:
            state[sym]["entry_price"] = float(positions[sym].avg_entry_price)
            continue
        info = state.pop(sym)
        try:
            od = retry(lambda: tc.get_orders(GetOrdersRequest(status=QueryOrderStatus.CLOSED, symbols=[sym], limit=10)),
                       label="closed orders")
            sells = [o for o in od if o.side == OrderSide.SELL and o.filled_avg_price]
            if sells:
                px = float(sells[0].filled_avg_price)
                info.update({"exit_price": px, "ret": px / info["entry_price"] - 1,
                             "exit_time": now.isoformat()})
                closed.append(info)
                print(f"  closed {sym}: {info['ret'] * 100:+.2f}%")
        except Exception as e:
            print(f"  reconcile {sym}: {e}")
    save_json(LIVE_CLOSED_PATH, closed[-1000:])

    # kill switch
    if equity / last_eq - 1 < -args.daily_loss_limit:
        print(f"Daily loss limit hit ({args.daily_loss_limit * 100:.1f}%). Flattening bot positions.")
        for sym in list(state.keys()):
            _flatten(tc, sym)
        save_json(LIVE_STATE_PATH, {})
        return

    # time-based exits (matches backtest horizon / no overnight holds)
    for sym, info in list(state.items()):
        age = (now - datetime.fromisoformat(info["entry_time"])).total_seconds() / 60
        if sym in positions and (age >= p["horizon"] * BAR_MIN or mins_to_close <= 10):
            print(f"  time exit {sym} (held {age:.0f} min)")
            if _flatten(tc, sym):
                state.pop(sym, None)
    save_json(LIVE_STATE_PATH, state)

    if not clock.is_open or mins_to_close <= 20:
        return

    # signals
    df = fetch_bars(WATCHLIST, 5, use_cache=False, synthetic=False)
    if df.empty:
        print("No bar data."); return
    open_orders = retry(lambda: tc.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN)),
                        label="open orders")
    busy = set(positions.keys()) | {o.symbol for o in open_orders}
    cands = []
    for sym, grp in df.groupby("symbol"):
        if len(grp) < 80 or sym in busy:
            continue
        f = compute_symbol_frame(grp)
        if f["bod"][-1] < cfg.min_bod:
            continue
        if (now - f["g"]["timestamp"].iloc[-1].to_pydatetime()).total_seconds() > 12 * 60:
            continue  # stale bar
        S = np.hstack([f["tech"][-1:], ml_signals(ml_bundle, f["X_ml"].iloc[[-1]])]).astype(np.float32)
        score = float(S[0] @ wn)
        thr = p["entry_thr"] + (p["choppy_pen"] if f["choppy"][-1] else 0.0)
        if score > thr:
            cands.append((score, sym, float(f["c"][-1]), S[0]))
    cands.sort(reverse=True)

    slots = cfg.max_positions - len(state)
    print(f"  {len(cands)} signals above threshold | {slots} open slots")
    alloc = min(equity * args.position_pct, float(acct.buying_power) * 0.9 / max(1, cfg.max_positions))
    for score, sym, px, S in cands[:max(0, slots)]:
        qty = int(alloc // px)
        if qty < 1:
            continue
        try:
            order = tc.submit_order(MarketOrderRequest(
                symbol=sym, qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.DAY,
                order_class=OrderClass.BRACKET,
                take_profit=TakeProfitRequest(limit_price=round(px * (1 + p["take_profit"]), 2)),
                stop_loss=StopLossRequest(stop_price=round(px * (1 - p["stop"]), 2))))
            state[sym] = {"entry_time": now.isoformat(), "entry_price": px, "score": round(score, 4),
                          "order_id": str(order.id), "qty": qty,
                          "signals": {ALGO_NAMES[i]: round(float(S[i]), 3) for i in range(N_W)}}
            print(f"  BUY {sym} x{qty} @ ~{px:.2f} | score {score:+.3f} | "
                  f"SL {p['stop'] * 100:.2f}% TP {p['take_profit'] * 100:.2f}% | hold <= {p['horizon']} bars")
        except Exception as e:
            print(f"  order failed {sym}: {e}")
    save_json(LIVE_STATE_PATH, state)


def cmd_trade(args):
    champ = load_json(CHAMPION_PATH, None)
    if not champ:
        print("No champion found. Run: python paca.py train"); return
    if not champ.get("deployable") and not args.force:
        print("Champion failed the deployability gate (see `status`). Retrain, or pass --force."); return
    if not IS_PAPER and not args.allow_live:
        print("ALPACA_BASE_URL is not a paper endpoint. Pass --allow-live if you really mean it."); return
    ml_bundle = joblib.load(ML_PATH) if champ.get("uses_ml") and os.path.exists(ML_PATH) else None
    if champ.get("uses_ml") and ml_bundle is None:
        print(f"{ML_PATH} missing; retrain."); return

    from alpaca.trading.client import TradingClient
    tc = TradingClient(API_KEY, SECRET_KEY, paper=IS_PAPER)

    while True:
        try:
            run_once(tc, champ, ml_bundle, args)
        except Exception as e:
            import traceback
            print(f"run error: {type(e).__name__}: {e}")
            tb = traceback.extract_tb(e.__traceback__)[-1]
            print(f"  (at line {tb.lineno} in {tb.name}; will retry next cycle)" if not args.once else
                  f"  (at line {tb.lineno} in {tb.name})")
        if args.once:
            break
        sleep = BAR_MIN * 60 - (time.time() % (BAR_MIN * 60)) + 15
        time.sleep(sleep)


def cmd_status(args):
    c = load_json(CHAMPION_PATH, None)
    if not c:
        print("No champion yet."); return
    print(f"Trained: {c['trained_at']} | deployable: {c['deployable']}")
    for k, m in c["metrics"].items():
        print(f"  {k}: {m}")
    print("Params:", c["params"])
    for k, v in sorted(c["weights"].items(), key=lambda kv: -abs(kv[1])):
        if abs(v) > 0.05:
            print(f"  {k:28s} {v:+.3f}")
    closed = load_json(LIVE_CLOSED_PATH, [])
    if closed:
        r = np.array([x["ret"] for x in closed])
        print(f"\nLive closed trades: {len(r)} | win {np.mean(r > 0) * 100:.1f}% | avg {r.mean() * 1e4:+.1f} bps")


def main():
    ap = argparse.ArgumentParser(description="GA trading bot")
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("--pop", type=int, default=120)
    t.add_argument("--gens", type=int, default=60)
    t.add_argument("--days", type=int, default=120)
    t.add_argument("--n-symbols", type=int, default=40)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--cost-bps", type=float, default=6.0, help="per side")
    t.add_argument("--max-positions", type=int, default=10)
    t.add_argument("--warm-start", action="store_true")
    t.add_argument("--refresh-data", action="store_true")
    t.add_argument("--no-ml", action="store_true", help="disable the 4 sklearn signals")
    t.add_argument("--synthetic", action="store_true", help="fake data smoke test")
    t.set_defaults(fn=cmd_train)

    r = sub.add_parser("trade")
    r.add_argument("--once", action="store_true")
    r.add_argument("--force", action="store_true")
    r.add_argument("--allow-live", action="store_true")
    r.add_argument("--position-pct", type=float, default=0.05)
    r.add_argument("--daily-loss-limit", type=float, default=0.03)
    r.set_defaults(fn=cmd_trade)

    s = sub.add_parser("status")
    s.set_defaults(fn=cmd_status)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
=======
    predictions = get_live_ensemble_predictions(all_symbols, bundle)
    buy_threshold = bundle["pred_std"] * 0.5
    sell_threshold = -bundle["pred_std"] * 0.5
    print(f"Scored {len(predictions)} symbols across 20 algorithms | Meta Buy Threshold: {buy_threshold:.6f}")

    top_5 = sorted(predictions.items(), key=lambda x: x[1]["meta_pred"], reverse=True)[:5]
    for sym, info in top_5:
        print(
            f"  Top Ensemble -> {sym}: meta_pred={info['meta_pred']:+.6f} | "
            f"Votes: {info['bullish_algos']} Bull / {info['bearish_algos']} Bear @ ${info['price']:.2f}"
        )

    # 1. Exit positions when Meta-Learner flips bearish or stop-loss/take-profit triggers
    for p in held_positions:
        pl_pct = float(p.unrealized_plpc)
        info = predictions.get(p.symbol)

        if pl_pct <= -0.015:
            print(f"ENSEMBLE STOP-LOSS {p.symbol}: {pl_pct * 100:.2f}%")
            trading_client.close_position(p.symbol)
        elif pl_pct >= 0.025:
            print(f"ENSEMBLE TAKE-PROFIT {p.symbol}: +{pl_pct * 100:.2f}%")
            trading_client.close_position(p.symbol)
        elif info and info["meta_pred"] <= sell_threshold:
            print(f"ENSEMBLE EXIT {p.symbol}: meta_pred={info['meta_pred']:+.6f} ({info['bearish_algos']}/20 bearish)")
            trading_client.close_position(p.symbol)

    # 2. Enter top consensus signals
    open_orders = trading_client.get_orders(GetOrdersRequest(status=QueryOrderStatus.OPEN))
    excluded = held_symbols | {o.symbol for o in open_orders}

    candidates = sorted(
        [
            (sym, info)
            for sym, info in predictions.items()
            if sym not in excluded and info["meta_pred"] >= buy_threshold and info["price"] > 1.0
        ],
        key=lambda x: x[1]["meta_pred"],
        reverse=True,
    )

    position_budget = equity * 0.05  # 5% of equity per position
    orders_placed = 0

    for symbol, info in candidates[:10]:
        if buying_power < position_budget or buying_power < info["price"]:
            break

        qty = int(position_budget // info["price"])
        if qty > 0:
            print(
                f"ENSEMBLE BUY: {symbol} @ ${info['price']:.2f} | "
                f"Meta-Pred: {info['meta_pred']:+.6f} ({info['bullish_algos']}/20 bullish) | Qty: {qty}"
            )
            trading_client.submit_order(
                MarketOrderRequest(
                    symbol=symbol,
                    qty=qty,
                    side=OrderSide.BUY,
                    time_in_force=TimeInForce.DAY,
                )
            )
            buying_power -= qty * info["price"]
            orders_placed += 1

    print(f"Run complete. Ensemble orders placed: {orders_placed}")


if __name__ == "__main__":
    print("Fetching 21 days of 5-minute bars to train 20-Algorithm Meta-Learner...")
    raw_history = fetch_historical_bars(WATCHLIST[:30], days_back=21)
    ensemble_bundle = train_20_algo_meta_learner(raw_history)

    print(f"Connected to Alpaca ({'PAPER' if IS_PAPER else 'LIVE'} mode).")
    run_ensemble_bot(ensemble_bundle)
>>>>>>> 621e79aea8b8a569e9a13bd10ff44493e3a9f3ec
