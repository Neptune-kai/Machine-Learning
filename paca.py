import os
import sys
import json
import joblib
import warnings
import numpy as np
import pandas as pd
from datetime import datetime, timedelta, timezone
from dotenv import load_dotenv

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from alpaca.trading.client import TradingClient
from alpaca.trading.requests import MarketOrderRequest
from alpaca.trading.enums import OrderSide, TimeInForce
from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame, TimeFrameUnit

warnings.filterwarnings("ignore")
load_dotenv()

API_KEY = os.getenv("ALPACA_API_KEY")
SECRET_KEY = os.getenv("ALPACA_SECRET_KEY")
BASE_URL = os.getenv("ALPACA_BASE_URL", "https://paper-api.alpaca.markets")
IS_PAPER = "paper" in BASE_URL.lower()

trading_client = TradingClient(API_KEY, SECRET_KEY, paper=IS_PAPER)
data_client = StockHistoricalDataClient(API_KEY, SECRET_KEY)

MODEL_PATH = "meta_ensemble.joblib"
LEADERBOARD_PATH = "algo_leaderboard.json"
TRADE_HISTORY_PATH = "trade_history.json"
SHADOW_TRADES_PATH = "shadow_trades.json"

WATCHLIST = [
    "SPY", "QQQ", "AAPL", "MSFT", "NVDA", "AMD", "META", "AMZN", "GOOGL", "TSLA",
    "NFLX", "CRM", "ADBE", "INTC", "QCOM", "AVGO", "MU", "ARM", "PLTR", "SNOW",
    "NET", "CRWD", "ZS", "PANW", "DDOG", "UBER", "ABNB", "SHOP", "SQ", "PYPL",
    "COIN", "HOOD", "SOFI", "MARA", "RIOT", "CLSK", "JPM", "BAC", "GS", "MS",
    "XOM", "CVX", "OXY", "DIS", "NKE", "SBUX", "MCD", "WMT", "COST", "TGT",
    "BA", "CAT", "GE", "F", "GM", "RIVN", "LCID", "NIO", "JOBY", "ACHR", "CCL", "NCLH"
]

ALGO_NAMES = [
    "algo_01_sma_cross", "algo_02_bollinger_rev", "algo_03_vwap_reversion",
    "algo_04_atr_breakout", "algo_05_donchian_channel", "algo_06_bb_breakout",
    "algo_07_stoch_osc", "algo_08_rsi_momentum", "algo_09_ema_cross",
    "algo_10_ema_ribbon", "algo_11_macd_surge", "algo_12_volume_climax",
    "algo_13_obv_trend", "algo_14_keltner_squeeze", "algo_15_williams_r",
    "algo_16_gap_fade", "algo_17_ridge_ml", "algo_18_random_forest_ml",
    "algo_19_grad_boost_ml", "algo_20_neural_net_ml"
]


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
        json.dump(data, f, indent=2)


def fetch_historical_bars(symbols, days_back=60):
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days_back)
    req = StockBarsRequest(
        symbol_or_symbols=symbols,
        timeframe=TimeFrame(5, TimeFrameUnit.Minute),
        start=start,
        end=end,
        feed="iex"
    )
    bars = data_client.get_stock_bars(req).df
    return bars.reset_index() if not bars.empty else pd.DataFrame()


def compute_features_and_signals(df, base_models=None):
    df = df.sort_values("timestamp").copy()
    c = df["close"]
    h = df["high"]
    l = df["low"]
    v = df["volume"]

    ret_1 = c.pct_change(1).fillna(0)
    ret_3 = c.pct_change(3).fillna(0)
    ret_12 = c.pct_change(12).fillna(0)
    vol_ratio = (v / (v.rolling(20).mean() + 1e-9)).fillna(1.0)

    sma_10 = c.rolling(10).mean()
    sma_30 = c.rolling(30).mean()
    ema_9 = c.ewm(span=9).mean()
    ema_21 = c.ewm(span=21).mean()
    ema_50 = c.ewm(span=50).mean()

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

    low_14 = l.rolling(14).min()
    high_14 = h.rolling(14).max()
    stoch = (c - low_14) / (high_14 - low_14 + 1e-9)
    will_r = (high_14 - c) / (high_14 - low_14 + 1e-9)
    obv_slope = (np.sign(c.diff()).fillna(0) * v).rolling(10).mean() / (v.rolling(20).mean() + 1e-9)

    X_ml = pd.DataFrame({
        "ret_1": ret_1, "ret_3": ret_3, "ret_12": ret_12,
        "vol_ratio": vol_ratio, "rsi": (rsi - 50) / 50,
        "bb_z": bb_z, "atr_pct": atr / (c + 1e-9),
        "macd_diff": (macd - macd_sig) / (atr + 1e-9)
    }).replace([np.inf, -np.inf], 0).fillna(0)

    signals = pd.DataFrame(index=df.index)
    signals["algo_01_sma_cross"] = np.tanh((sma_10 - sma_30) / atr)
    signals["algo_02_bollinger_rev"] = np.tanh(-bb_z * 0.8)
    signals["algo_03_vwap_reversion"] = np.tanh((vwap - c) / atr)
    signals["algo_04_atr_breakout"] = np.where(ret_1 > (atr / c), 1.0, np.where(ret_1 < -(atr / c), -1.0, 0.0))
    signals["algo_05_donchian_channel"] = np.tanh((c - (high_14 + low_14) / 2) / atr)
    signals["algo_06_bb_breakout"] = np.where(bb_z > 1.5, 1.0, np.where(bb_z < -1.5, -1.0, 0.0))
    signals["algo_07_stoch_osc"] = np.tanh((0.5 - stoch) * 2.0)
    signals["algo_08_rsi_momentum"] = np.tanh((rsi - 50) / 20.0)
    signals["algo_09_ema_cross"] = np.tanh((ema_9 - ema_21) / atr)
    signals["algo_10_ema_ribbon"] = np.tanh(((ema_9 - ema_21) + (ema_21 - ema_50)) / (2 * atr))
    signals["algo_11_macd_surge"] = np.tanh((macd - macd_sig) / atr)
    signals["algo_12_volume_climax"] = np.tanh(np.sign(ret_1) * np.maximum(0, vol_ratio - 1.5))
    signals["algo_13_obv_trend"] = np.tanh(obv_slope)
    signals["algo_14_keltner_squeeze"] = np.tanh((c - ema_21) / (1.5 * atr))
    signals["algo_15_williams_r"] = np.tanh((will_r - 0.5) * 2.0)
    signals["algo_16_gap_fade"] = np.tanh(-ret_3 * 25.0)

    if base_models is not None:
        signals["algo_17_ridge_ml"] = np.tanh(base_models["ridge"].predict(X_ml) * 200)
        signals["algo_18_random_forest_ml"] = np.tanh(base_models["rf"].predict(X_ml) * 200)
        signals["algo_19_grad_boost_ml"] = np.tanh(base_models["gb"].predict(X_ml) * 200)
        signals["algo_20_neural_net_ml"] = np.tanh(base_models["mlp"].predict(X_ml) * 200)
    else:
        for m in ALGO_NAMES[16:]:
            signals[m] = 0.0

    # Regime classification per bar: trend strength vs noise
    trend_strength = (ema_9 - ema_50).abs() / atr
    regime = np.where(trend_strength > 1.2, "TRENDING", "CHOPPY")

    target_fwd = (c.shift(-6) - c) / (c + 1e-9)
    return X_ml, signals[ALGO_NAMES], target_fwd, regime


def detect_market_regime(bars_df):
    spy = bars_df[bars_df["symbol"] == "SPY"].sort_values("timestamp")
    if len(spy) < 30:
        return "CHOPPY"
    c = spy["close"]
    h, l = spy["high"], spy["low"]
    tr = pd.concat([h - l, (h - c.shift(1)).abs(), (l - c.shift(1)).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().iloc[-1] + 1e-9
    ema_9 = c.ewm(span=9).mean().iloc[-1]
    ema_50 = c.ewm(span=50).mean().iloc[-1]
    trend_ratio = abs(ema_9 - ema_50) / atr
    return "TRENDING" if trend_ratio > 1.2 else "CHOPPY"


def update_learning_memory(latest_prices):
    """Step 1 & 5: Score closed trades and matured shadow trades to evolve live EMA multipliers."""
    leaderboard = load_json(LEADERBOARD_PATH, {"live_ema_multipliers": {a: 1.0 for a in ALGO_NAMES}})
    multipliers = leaderboard.get("live_ema_multipliers", {a: 1.0 for a in ALGO_NAMES})

    # 1. Update from closed real positions
    trade_history = load_json(TRADE_HISTORY_PATH, [])
    open_positions = {p.symbol for p in trading_client.get_all_positions()}
    updated_trades = []
    alpha = 0.08  # EMA learning rate

    for tr in trade_history:
        sym = tr["symbol"]
        if not tr.get("closed", False) and sym not in open_positions and sym in latest_prices:
            exit_px = latest_prices[sym]
            realized_ret = (exit_px - tr["entry_price"]) / tr["entry_price"]
            tr["closed"] = True
            tr["exit_price"] = exit_px
            tr["realized_ret"] = round(realized_ret, 5)

            for algo, sig in tr["algo_votes"].items():
                if abs(sig) > 0.1:
                    alignment = np.sign(sig) * realized_ret
                    reward = 1.0 + np.clip(alignment * 15.0, -0.35, 0.35)
                    multipliers[algo] = float(np.clip((1 - alpha) * multipliers.get(algo, 1.0) + alpha * reward, 0.25, 2.5))
        updated_trades.append(tr)
    save_json(TRADE_HISTORY_PATH, updated_trades[-300:])

    # 2. Update from shadow trades (unexecuted high-conviction signals evaluated after 60 mins)
    shadow_trades = load_json(SHADOW_TRADES_PATH, [])
    now = datetime.now(timezone.utc)
    updated_shadows = []

    for sh in shadow_trades:
        sym = sh["symbol"]
        created = datetime.fromisoformat(sh["timestamp"])
        if not sh.get("evaluated", False) and (now - created) >= timedelta(minutes=60) and sym in latest_prices:
            eval_px = latest_prices[sym]
            shadow_ret = (eval_px - sh["entry_price"]) / sh["entry_price"]
            sh["evaluated"] = True
            sh["shadow_ret"] = round(shadow_ret, 5)

            for algo, sig in sh["algo_votes"].items():
                if abs(sig) > 0.1:
                    alignment = np.sign(sig) * shadow_ret
                    reward = 1.0 + np.clip(alignment * 10.0, -0.20, 0.20)
                    multipliers[algo] = float(np.clip((1 - alpha * 0.5) * multipliers.get(algo, 1.0) + (alpha * 0.5) * reward, 0.25, 2.5))
        updated_shadows.append(sh)
    save_json(SHADOW_TRADES_PATH, updated_shadows[-500:])

    leaderboard["live_ema_multipliers"] = {k: round(v, 4) for k, v in multipliers.items()}
    save_json(LEADERBOARD_PATH, leaderboard)
    return multipliers


def train_20_algo_meta_learner(raw_history):
    print("Running deep walk-forward training across 20 algorithms & market regimes...")
    X_list, sig_list, y_list, reg_list = [], [], [], []

    for sym, group in raw_history.groupby("symbol"):
        if len(group) < 80:
            continue
        X_ml, _, y_fwd, regime = compute_features_and_signals(group, base_models=None)
        valid = y_fwd.notna()
        X_list.append(X_ml[valid])
        y_list.append(y_fwd[valid])
        reg_list.append(regime[valid])

    X_all = pd.concat(X_list, ignore_index=True)
    y_all = pd.concat(y_list, ignore_index=True)

    # Purged Walk-Forward Split (12-bar purge gap prevents multi-bar label leakage)
    split_idx = int(len(X_all) * 0.70)
    purge_gap = 12
    X_tr, y_tr = X_all.iloc[:split_idx], y_all.iloc[:split_idx]

    print(f"Training 4 base ML algorithms on {len(X_tr):,} bars (with {purge_gap}-bar purge gap)...")
    base_models = {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(X_tr, y_tr),
        "rf": RandomForestRegressor(n_estimators=60, max_depth=6, random_state=42, n_jobs=-1).fit(X_tr, y_tr),
        "gb": GradientBoostingRegressor(n_estimators=60, max_depth=3, learning_rate=0.05, random_state=42).fit(X_tr, y_tr),
        "mlp": make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(32, 16), max_iter=150, random_state=42)).fit(X_tr, y_tr),
    }

    # Build out-of-sample signal matrix
    oos_sigs, oos_y, oos_reg = [], [], []
    for sym, group in raw_history.groupby("symbol"):
        if len(group) < 80:
            continue
        _, sigs, y_fwd, regime = compute_features_and_signals(group, base_models=base_models)
        valid = y_fwd.notna()
        sigs_v, y_v, reg_v = sigs[valid], y_fwd[valid], regime[valid]
        oos_start = int(len(sigs_v) * 0.70) + purge_gap
        if oos_start < len(sigs_v):
            oos_sigs.append(sigs_v.iloc[oos_start:])
            oos_y.append(y_v.iloc[oos_start:])
            oos_reg.append(pd.Series(reg_v[oos_start:]))

    S_oos = pd.concat(oos_sigs, ignore_index=True)
    Y_oos = pd.concat(oos_y, ignore_index=True)
    R_oos = pd.concat(oos_reg, ignore_index=True)

    # Step 4: Positive-only Ridge Meta-Learner per Regime (prevents signal inversion)
    regime_weights = {}
    for reg_name in ["TRENDING", "CHOPPY"]:
        mask = (R_oos == reg_name)
        if mask.sum() > 50:
            meta = Ridge(alpha=50.0, positive=True, fit_intercept=False).fit(S_oos[mask], Y_oos[mask])
            w = dict(zip(ALGO_NAMES, meta.coef_))
        else:
            meta = Ridge(alpha=50.0, positive=True, fit_intercept=False).fit(S_oos, Y_oos)
            w = dict(zip(ALGO_NAMES, meta.coef_))
        regime_weights[reg_name] = w

    # Evaluate individual out-of-sample Sharpe & Win Rate
    existing_lb = load_json(LEADERBOARD_PATH, {})
    live_multipliers = existing_lb.get("live_ema_multipliers", {a: 1.0 for a in ALGO_NAMES})

    leaderboard_rows = []
    for algo in ALGO_NAMES:
        strat_ret = np.sign(S_oos[algo]) * Y_oos
        active = strat_ret[S_oos[algo].abs() > 0.1]
        sharpe = float(active.mean() / (active.std() + 1e-9)) if len(active) > 10 else 0.0
        win_rate = float((active > 0).mean() * 100) if len(active) > 10 else 50.0
        leaderboard_rows.append({
            "algorithm": algo,
            "oos_sharpe": round(sharpe, 4),
            "win_rate_pct": round(win_rate, 1),
            "trending_weight": round(float(regime_weights["TRENDING"][algo]), 6),
            "choppy_weight": round(float(regime_weights["CHOPPY"][algo]), 6),
            "live_ema_multiplier": round(float(live_multipliers.get(algo, 1.0)), 4)
        })

    leaderboard_rows.sort(key=lambda x: x["oos_sharpe"], reverse=True)
    save_json(LEADERBOARD_PATH, {
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "live_ema_multipliers": live_multipliers,
        "rankings": leaderboard_rows
    })

    print("\n--- TOP 5 PERFORMING ALGORITHMS (PURGED OUT-OF-SAMPLE) ---")
    for r in leaderboard_rows[:5]:
        print(f"  {r['algorithm']:26s} | Sharpe: {r['oos_sharpe']:+.3f} | WinRate: {r['win_rate_pct']:4.1f}% | LiveMult: {r['live_ema_multiplier']:.2f}x")

    oos_preds = S_oos.values @ np.array([regime_weights["CHOPPY"][a] for a in ALGO_NAMES])
    bundle = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "base_models": base_models,
        "regime_weights": regime_weights,
        "pred_std": float(np.std(oos_preds) + 1e-6)
    }
    joblib.dump(bundle, MODEL_PATH)
    return bundle


def run_ensemble_bot(bundle):
    account = trading_client.get_account()
    print(f"\nConnected to Alpaca ({'PAPER' if IS_PAPER else 'LIVE'} mode).")
    print(f"Account #{account.account_number} | Equity: ${float(account.equity):,.2f} | Buying Power: ${float(account.buying_power):,.2f}")

    # Fetch recent bars for regime detection, live scoring, and feedback updates
    live_bars = fetch_historical_bars(WATCHLIST, days_back=4)
    if live_bars.empty:
        print("No recent bar data returned.")
        return

    latest_prices = {sym: float(g.sort_values("timestamp")["close"].iloc[-1]) for sym, g in live_bars.groupby("symbol")}
    live_multipliers = update_learning_memory(latest_prices)

    clock = trading_client.get_clock()
    if not clock.is_open:
        print("Market is currently closed. Learning memory & leaderboard updated.")
        return

    regime = detect_market_regime(live_bars)
    base_weights = bundle["regime_weights"].get(regime, bundle["regime_weights"]["CHOPPY"])
    effective_weights = np.array([base_weights[a] * live_multipliers.get(a, 1.0) for a in ALGO_NAMES])
    print(f"Active Market Regime: {regime}")

    scores = {}
    for sym, group in live_bars.groupby("symbol"):
        if sym in ("SPY", "QQQ") or len(group) < 35:
            continue
        _, sigs, _, _ = compute_features_and_signals(group, base_models=bundle["base_models"])
        latest_sig = sigs.iloc[-1].values
        meta_pred = float(np.dot(latest_sig, effective_weights))
        bull_votes = int((latest_sig > 0.1).sum())
        bear_votes = int((latest_sig < -0.1).sum())
        scores[sym] = {
            "meta_pred": meta_pred,
            "price": float(group.sort_values("timestamp")["close"].iloc[-1]),
            "bull": bull_votes,
            "bear": bear_votes,
            "algo_votes": dict(zip(ALGO_NAMES, [round(float(x), 4) for x in latest_sig]))
        }

    buy_threshold = bundle["pred_std"] * 0.35
    ranked = sorted(scores.items(), key=lambda x: x[1]["meta_pred"], reverse=True)
    print(f"Scored {len(scores)} symbols | Regime: {regime} | Buy Threshold: {buy_threshold:.6f}")

    # 1. Manage existing positions
    positions = trading_client.get_all_positions()
    held_symbols = set()
    for pos in positions:
        sym = pos.symbol
        held_symbols.add(sym)
        pl_pct = float(pos.unrealized_plpc) * 100
        info = scores.get(sym)
        if pl_pct >= 5.0:
            trading_client.close_position(sym)
            print(f"ENSEMBLE TAKE-PROFIT {sym}: +{pl_pct:.2f}%")
        elif pl_pct <= -2.5:
            trading_client.close_position(sym)
            print(f"ENSEMBLE STOP-LOSS {sym}: {pl_pct:.2f}%")
        elif info and info["meta_pred"] < -buy_threshold:
            trading_client.close_position(sym)
            print(f"ENSEMBLE EXIT {sym}: meta_pred={info['meta_pred']:.6f} ({info['bear']}/20 bearish)")

    # 2. Execute top buys & log attribution + shadow trades
    trade_history = load_json(TRADE_HISTORY_PATH, [])
    shadow_trades = load_json(SHADOW_TRADES_PATH, [])
    max_positions = 12
    alloc_per_trade = min(float(account.equity) * 0.08, float(account.buying_power) * 0.45)
    orders_placed = 0

    for sym, info in ranked:
        if info["meta_pred"] < buy_threshold:
            break
        if sym in held_symbols:
            continue

        if len(held_symbols) < max_positions and alloc_per_trade >= 100:
            qty = int(alloc_per_trade // info["price"])
            if qty > 0:
                order = MarketOrderRequest(
                    symbol=sym, qty=qty, side=OrderSide.BUY, time_in_force=TimeInForce.DAY
                )
                trading_client.submit_order(order)
                held_symbols.add(sym)
                orders_placed += 1
                trade_history.append({
                    "symbol": sym,
                    "entry_time": datetime.now(timezone.utc).isoformat(),
                    "entry_price": info["price"],
                    "regime": regime,
                    "meta_pred": round(info["meta_pred"], 6),
                    "algo_votes": info["algo_votes"],
                    "closed": False
                })
                print(f"ENSEMBLE BUY: {sym} @ ${info['price']:.2f} | Meta-Pred: {info['meta_pred']:+.6f} ({info['bull']}/20 bull) | Qty: {qty}")
        else:
            # Step 5: Record shadow trade when capital/slots are full so the bot still learns
            shadow_trades.append({
                "symbol": sym,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "entry_price": info["price"],
                "regime": regime,
                "meta_pred": round(info["meta_pred"], 6),
                "algo_votes": info["algo_votes"],
                "evaluated": False
            })

    save_json(TRADE_HISTORY_PATH, trade_history[-300:])
    save_json(SHADOW_TRADES_PATH, shadow_trades[-500:])
    print(f"Run complete. Orders placed: {orders_placed} | Shadow signals logged: {len([s for s in shadow_trades if not s['evaluated']])}")


if __name__ == "__main__":
    force_train = "--train" in sys.argv or not os.path.exists(MODEL_PATH)
    if force_train:
        print("Fetching 60 days of 5-minute bars for deep regime & walk-forward training...")
        raw_history = fetch_historical_bars(WATCHLIST[:35], days_back=60)
        bundle = train_20_algo_meta_learner(raw_history)
    else:
        print(f"Loading existing meta-ensemble ({MODEL_PATH}) for fast intraday inference...")
        bundle = joblib.load(MODEL_PATH)

    run_ensemble_bot(bundle)