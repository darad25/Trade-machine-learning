import time
import numpy as np
import pandas as pd
import requests
import joblib
from binance.um_futures import UMFutures
import warnings
warnings.filterwarnings('ignore')

# --- 1. CONFIGURATION & IDENTITY ---
API_KEY = "your_testnet_key"
API_SECRET = "your_testnet_secret"
BASE_URL = "https://testnet.binancefuture.com" 
client = UMFutures(key=API_KEY, secret=API_SECRET, base_url=BASE_URL)
SYMBOL = "ETHUSDT"
WALLET_BALANCE = 100.0 
EPS = 1e-12

def load_features():
    raw_features = []
    with open('../datafeaturestudy/linearcorrelationmatrix/selected_features.txt', 'r') as f:
        for line in f:
            line = line.strip().rstrip('.')
            if not line or line.startswith("#"): continue
            raw_features.append(line.split('|')[0].strip())
    features = [f.replace("_close", "_rel_change") for f in raw_features]
    return [f for f in features if f != 'h071_close']

# --- 2. LIVE FEATURE PIPELINE ---
def fetch_recent_data():
    session = requests.Session()
    # Fetch last 1500 hours (~62 days) for rolling indicators
    url = "https://fapi.binance.com/fapi/v1/klines"
    res = session.get(url, params={"symbol": SYMBOL, "interval": "1h", "limit": 1500}, timeout=10)
    klines = res.json()
    
    df = pd.DataFrame(klines, columns=["ts", "o", "h", "l", "c", "v", "cts", "qv", "n", "tb", "tq", "i"])
    for c in ["o","h","l","c","v","qv","n","tb","tq"]: df[c] = pd.to_numeric(df[c])
    df["open_time"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    
    start_ts = int(df["ts"].iloc[0])
    fund_res = session.get("https://fapi.binance.com/fapi/v1/fundingRate", params={"symbol": SYMBOL, "startTime": start_ts, "limit": 1000})
    f_df = pd.DataFrame(fund_res.json())
    if not f_df.empty:
        f_df["funding_time"] = pd.to_datetime(f_df["fundingTime"], unit="ms", utc=True)
        f_df["fundingRate"] = f_df["fundingRate"].astype(float)
    else:
        f_df = pd.DataFrame({"funding_time": df["open_time"], "fundingRate": 0.0})
        
    return df, f_df

def build_live_features(df, funding_df, features_list):
    df = pd.merge_asof(df.sort_values("open_time"), 
                       funding_df.sort_values("funding_time"), 
                       left_on="open_time", right_on="funding_time", 
                       direction="backward")
                       
    df["funding_z"] = (df["fundingRate"] - df["fundingRate"].rolling(24*30).mean()) / (df["fundingRate"].rolling(24*30).std() + EPS)
    df["hourly_ret"] = np.log(df["c"] / (df["c"].shift(1) + EPS))
    df["volatility"] = df["hourly_ret"].rolling(24).std()
    
    def rolling_zscore(series, window):
        return (series - series.rolling(window).mean()) / (series.rolling(window).std(ddof=0) + EPS)
        
    df["volume_z_24h"] = rolling_zscore(np.log(df["v"] + EPS), 24)
    df["taker_imbalance"] = (df["tb"] - (df["v"] - df["tb"])) / (df["v"] + EPS)
    
    last_72 = df.iloc[-72:].reset_index(drop=True)
    if len(last_72) < 72:
        return None, None
        
    row_dict = {}
    for h_idx, h_row in last_72.iterrows():
        prefix = f"h{h_idx:03d}_"
        row_dict[f"{prefix}close"] = h_row["c"]
        row_dict[f"{prefix}vol_z"] = h_row["volume_z_24h"]
        row_dict[f"{prefix}imbalance"] = h_row["taker_imbalance"]
        row_dict[f"{prefix}volatility"] = h_row["volatility"]
        row_dict[f"{prefix}funding_rate"] = h_row["fundingRate"]
        row_dict[f"{prefix}funding_z"] = h_row["funding_z"]
        
    flat_df = pd.DataFrame([row_dict])
    
    close_cols = [col for col in flat_df.columns if "_close" in col]
    current_price_col = "h071_close"
    
    for col in close_cols:
        if col == current_price_col: continue
        new_col_name = col.replace("_close", "_rel_change")
        flat_df[new_col_name] = (flat_df[col] / (flat_df[current_price_col] + EPS)) - 1
        flat_df.drop(columns=[col], inplace=True)
        
    flat_df.drop(columns=[current_price_col], inplace=True)
    
    for feat in features_list:
        if feat not in flat_df.columns:
            flat_df[feat] = 0.0
            
    h071_volatility = last_72.iloc[-1]["volatility"]
    
    return flat_df[features_list].values, h071_volatility

# --- 3. THE 3-STAGE COMMITTEE INFERENCE ---
def generate_3stage_committee_signals(X_test, scout, auditor, judge, prob_threshold=0.60):
    scout_preds = scout.predict(X_test)
    X_meta = np.column_stack([X_test, scout_preds])
    auditor_probs = auditor.predict_proba(X_meta)[:, 1]
    X_final_test = np.column_stack([X_meta, auditor_probs])
    
    final_confidence = judge.predict_proba(X_final_test)[:, 1][0]
    
    signal = 0
    if final_confidence >= prob_threshold:
        signal = 1 if scout_preds[0] > 0 else -1
            
    return signal, final_confidence, auditor_probs[0]


# --- 4. THE EXECUTION ENGINE ---
def place_post_only_order(side, qty, price):
    try:
        response = client.new_order(
            symbol=SYMBOL,
            side=side,
            type="LIMIT",
            quantity=qty,
            price=price,
            timeInForce="GTX"
        )
        return response
    except Exception as e:
        print(f"Entry Blocked: {e}")
        return None

def set_hard_stop(side, qty, entry_price):
    stop_price = round(entry_price * 0.975, 2) if side == "BUY" else round(entry_price * 1.025, 2)
    stop_side = "SELL" if side == "BUY" else "BUY"
    
    try:
        client.new_order(
            symbol=SYMBOL,
            side=stop_side,
            type="STOP_MARKET",
            stopPrice=stop_price,
            closePosition="true"
        )
        print(f"🛡️ Hard Stop-Loss active at price: {stop_price}")
    except Exception as e:
        print(f"Stop-Loss Error: {e}")

def run_execution_cycle():
    print("[*] Fetching Latest Binance Data...")
    df, f_df = fetch_recent_data()
    features_list = load_features()
    
    print("[*] Building Features...")
    X_test, volatility = build_live_features(df, f_df, features_list)
    if X_test is None:
        print("Data insufficient.")
        return
        
    print("[*] Loading Committee Models...")
    try:
        scout = joblib.load("../training/committee_scout.pkl")
        auditor = joblib.load("../training/committee_auditor.pkl")
        judge = joblib.load("../training/committee_judge.pkl")
    except FileNotFoundError:
        print("Missing .pkl files! Train models via training.py first.")
        return

    print("[*] Evaluating Committee Inference...")
    signal, final_confidence, aud_prob = generate_3stage_committee_signals(X_test, scout, auditor, judge, prob_threshold=0.60)
    
    try:
        current_price = float(client.ticker_price(SYMBOL)['price'])
    except Exception as e:
        print("Could not fetch current price. Using h071_close proxy.")
        current_price = float(df.iloc[-1]['c'])
    
    pos_scale = float(np.clip(0.02 / (volatility + EPS), 0.01, 1.0) * 0.1)
    qty = max(0.001, round((WALLET_BALANCE * pos_scale * 10) / current_price, 3)) 
    
    print(f"--- Inference ---")
    print(f"  Confidence: {final_confidence:.2%} (Needs 60%) | Auditor Prob: {aud_prob:.2%}")
    print(f"  Vol Status: {volatility:.5f}")
    
    if signal != 0:
        print(f"--- Signal Detected: {'LONG' if signal == 1 else 'SHORT'} ---")
        
        try:
            client.change_leverage(symbol=SYMBOL, leverage=10)
        except Exception: 
            pass
        
        side = "BUY" if signal == 1 else "SELL"
        entry_p = round(current_price * 0.9998 if side == "BUY" else current_price * 1.0002, 2)
        
        print(f"Placing {side} for {qty} ETH at {entry_p}")
        order = place_post_only_order(side, qty, entry_p)
        
        if order:
            print(f"Successfully entered at {entry_p}.")
            set_hard_stop(side, qty, entry_p)
    else:
        print("--- Signal Rejected (Below Threshold). Cash Position Maintained. ---")

if __name__ == "__main__":
    run_execution_cycle()