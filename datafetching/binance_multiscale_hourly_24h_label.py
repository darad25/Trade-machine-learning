#!/usr/bin/env python3
"""
binance_multiscale_hourly_24h_label.py
Optimized for Feature Optimizer: Hourly rows, 24h forward-looking labels.
FIXED: Relative feature inversion and Price-Tag leakage removal.
"""

from __future__ import annotations
import argparse
import sys
import time
from datetime import datetime, timedelta, timezone
from typing import Iterable, List
import numpy as np
import pandas as pd
import requests

UTC = timezone.utc
EPS = 1e-12
BINANCE_FAPI_BASE = "https://fapi.binance.com"
ONE_HOUR_MS = 60 * 60 * 1000

# =========================
# Helpers
# =========================
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export hourly flat dataset with 24h forward labels.")
    parser.add_argument("--symbol", required=True, help="Example: ETHUSDT")
    parser.add_argument("--start", required=True, help="UTC start date. Example: 2024-01-01")
    parser.add_argument("--end", required=True, help="UTC end date. Example: 2026-04-02")
    parser.add_argument("--seq-len", type=int, default=72, help="Hours of lookback to flatten")
    parser.add_argument("--lookback-days", type=int, default=390, help="Buffer for indicators (EMA/RSI)")
    parser.add_argument("--sleep-seconds", type=float, default=0.12)
    parser.add_argument("--out", required=True, help="Output CSV path")
    return parser.parse_args()

def parse_utc_datetime(text: str, as_end_of_day_if_date_only: bool) -> datetime:
    raw = text.strip()
    if "T" not in raw and " " not in raw:
        dt = datetime.strptime(raw, "%Y-%m-%d").replace(tzinfo=UTC)
        if as_end_of_day_if_date_only: dt += timedelta(days=1)
        return dt
    dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)

def dt_to_ms(dt: datetime) -> int: return int(dt.timestamp() * 1000)

def rolling_zscore(series: pd.Series, window: int) -> pd.Series:
    return (series - series.rolling(window).mean()) / (series.rolling(window).std(ddof=0) + EPS)

# =========================
# API Fetching
# =========================
def get_json(session, url, params):
    res = session.get(url, params=params, timeout=30)
    if res.status_code != 200: raise RuntimeError(f"HTTP {res.status_code}: {res.text}")
    return res.json()

def fetch_klines_1h(session, symbol, start_ms, end_ms, sleep):
    rows, cursor = [], start_ms
    while cursor < end_ms:
        batch = get_json(session, f"{BINANCE_FAPI_BASE}/fapi/v1/klines", 
                         {"symbol": symbol.upper(), "interval": "1h", "startTime": cursor, "limit": 1500})
        if not batch: break
        rows.extend([r for r in batch if int(r[0]) < end_ms])
        cursor = int(batch[-1][0]) + ONE_HOUR_MS
        if len(batch) < 1500: break
        time.sleep(sleep)
    df = pd.DataFrame(rows, columns=["ts", "o", "h", "l", "c", "v", "cts", "qv", "n", "tb", "tq", "i"])
    for c in ["o","h","l","c","v","qv","n","tb","tq"]: df[c] = pd.to_numeric(df[c])
    df["open_time"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    return df.drop_duplicates("open_time").sort_values("open_time").reset_index(drop=True)

def fetch_funding_history(session, symbol, start_ms, end_ms, sleep):
    rows, cursor = [], start_ms
    while cursor <= end_ms:
        params = {"symbol": symbol.upper(), "startTime": cursor, "endTime": end_ms, "limit": 1000}
        batch = get_json(session, f"{BINANCE_FAPI_BASE}/fapi/v1/fundingRate", params)
        if not batch: break
        rows.extend(batch)
        cursor = int(batch[-1]["fundingTime"]) + 1
        if len(batch) < 1000: break
        time.sleep(sleep)
    if not rows: return pd.DataFrame(columns=["funding_time", "fundingRate"])
    df = pd.DataFrame(rows)
    df["funding_time"] = pd.to_datetime(df["fundingTime"], unit="ms", utc=True)
    df["fundingRate"] = df["fundingRate"].astype(float)
    return df

# =========================
# Processing
# =========================
def build_hourly_features(df: pd.DataFrame, funding_df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = pd.merge_asof(df.sort_values("open_time"), 
                       funding_df.sort_values("funding_time"), 
                       left_on="open_time", right_on="funding_time", 
                       direction="backward")
    
    # 24-hour rolling stats for Z-scores
    df["funding_z"] = (df["fundingRate"] - df["fundingRate"].rolling(24*30).mean()) / (df["fundingRate"].rolling(24*30).std() + EPS)
    df["hourly_ret"] = np.log(df["c"] / (df["c"].shift(1) + EPS))
    df["volatility"] = df["hourly_ret"].rolling(24).std()
    df["volume_z_24h"] = rolling_zscore(np.log(df["v"] + EPS), 24)
    df["taker_imbalance"] = (df["tb"] - (df["v"] - df["tb"])) / (df["v"] + EPS)
    
    # Label: Return over the NEXT 24 hours
    df["y_next_ret"] = np.log(df["c"].shift(-24) / (df["c"] + EPS))
    df["y_next_dir"] = (df["y_next_ret"] > 0).astype(float)
    return df

def build_flat_dataset(df: pd.DataFrame, seq_len: int, start_dt: datetime, end_dt: datetime) -> pd.DataFrame:
    targets = df[(df["open_time"] >= pd.Timestamp(start_dt)) & 
                 (df["open_time"] < pd.Timestamp(end_dt))].copy()
    lookup = df.set_index("open_time")
    all_rows = []
    
    print(f"[*] Processing {len(targets):,} hourly samples...")
    for i, current_time in enumerate(targets["open_time"]):
        window_start = current_time - pd.Timedelta(hours=seq_len - 1)
        window_times = pd.date_range(window_start, current_time, freq="1h", tz="UTC")
        
        if not all(t in lookup.index for t in window_times):
            continue
            
        window = lookup.loc[window_times].reset_index()
        row_dict = {
            "date_t": current_time,
            "y_next_ret": targets.iloc[i]["y_next_ret"],
            "y_next_dir": targets.iloc[i]["y_next_dir"]
        }
        
        for h_idx, h_row in window.iterrows():
            prefix = f"h{h_idx:03d}_"
            row_dict[f"{prefix}close"] = h_row["c"]
            row_dict[f"{prefix}vol_z"] = h_row["volume_z_24h"]
            row_dict[f"{prefix}imbalance"] = h_row["taker_imbalance"]
            row_dict[f"{prefix}volatility"] = h_row.get("volatility", np.nan)
            row_dict[f"{prefix}funding_rate"] = h_row.get("fundingRate", np.nan)
            row_dict[f"{prefix}funding_z"] = h_row.get("funding_z", np.nan)
            
        all_rows.append(row_dict)
    return pd.DataFrame(all_rows)

def build_relative_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    FIXED: Converts prices to relative change (Past/Current - 1) 
    and removes raw price leakage.
    """
    close_cols = [col for col in df.columns if "_close" in col]
    current_price_col = "h071_close" # h071 is the t=0 (now) hour
    
    if current_price_col not in df.columns:
        return df

    for col in close_cols:
        if col == current_price_col:
            continue
            
        new_col_name = col.replace("_close", "_rel_change")
        # Logic: If Past Price was 105 and Now is 100, rel_change is +5% (Premium)
        df[new_col_name] = (df[col] / (df[current_price_col] + EPS)) - 1
        df.drop(columns=[col], inplace=True)

    # CRITICAL: Drop the 'Now' price so the model cannot memorize absolute price levels
    df.drop(columns=[current_price_col], inplace=True)
    return df

def main():
    args = parse_args()
    s_dt = parse_utc_datetime(args.start, False)
    e_dt = parse_utc_datetime(args.end, True)
    
    f_start = s_dt - timedelta(days=args.lookback_days)
    f_end = e_dt + timedelta(days=2) 
    
    session = requests.Session()
    print(f"[*] Fetching 1h klines for {args.symbol}...")
    raw = fetch_klines_1h(session, args.symbol, dt_to_ms(f_start), dt_to_ms(f_end), args.sleep_seconds)
    
    print(f"[*] Fetching funding history...")
    funding_df = fetch_funding_history(session, args.symbol, dt_to_ms(f_start), dt_to_ms(f_end), args.sleep_seconds)
    
    print(f"[*] Building features...")
    feats = build_hourly_features(raw, funding_df)
    flat = build_flat_dataset(feats, args.seq_len, s_dt, e_dt)
    
    print(f"[*] Transforming into relative features & removing leakage...")
    final_flat = build_relative_features(flat)
    
    final = final_flat.dropna().reset_index(drop=True)
    final.to_csv(args.out, index=False)
    
    print(f"\n[!] Success: Saved {len(final):,} rows to {args.out}")
    print(f"[*] Features included: {len(final.columns) - 3} lagged features + metadata.")

if __name__ == "__main__":
    main() 