#!/usr/bin/env python3
"""
feature_optimizer.py
Refined Feature Selection & Regime Stability Pipeline for Crypto Futures.

Logic:
1. VIF: Prunes redundant daily context/engineered features.
2. LASSO: Performs 'tie-breaking' across 72h of flattened lags.
3. Regime Analysis: Drops features that flip correlation signs between High/Low Vol.
"""

import pandas as pd
import numpy as np
import argparse
import sys
from sklearn.linear_model import LassoCV, Lasso
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.outliers_influence import variance_inflation_factor

# Ignore Rank Warnings from VIF if data is nearly singular
import warnings
from statsmodels.tools.sm_exceptions import ConvergenceWarning
warnings.simplefilter('ignore', ConvergenceWarning)

def optimize_features(csv_path="C:/Users/D25/Downloads/TradeML/datafetching/eth_24h_training_data.csv", target='y_next_ret', vif_thresh=10.0, stability_thresh=0.12, days=390):
    print(f"[*] Loading dataset: {csv_path}")
    try:
        df = pd.read_csv(csv_path)
        nan_counts = df.isna().sum()
        cols_with_nans = nan_counts[nan_counts > 0].sort_values(ascending=False)
        
        if not cols_with_nans.empty:
            print("[*] NaN Audit: Following columns contain missing values:")
            print(cols_with_nans)
        else:
            print("[*] NaN Audit: No missing values (NaNs) found in any column.")
            
        print(f"[*] Rows before drop: {len(df)}")
        df = df.dropna()
        print(f"[*] Rows after drop: {len(df)}")
    except Exception as e:
        print(f"[!] Error loading CSV: {e}")
        return []

    if df.empty:
        print("[!] Dataset is empty after dropping NaNs.")
        return []

    # Metadata columns to exclude from training
    meta_cols = ['sample_id', 'symbol', 'date_t', 'y_next_ret', 'y_next_dir']
    
    # Identify non-numeric columns automatically just in case
    non_numeric = df.select_dtypes(exclude=[np.number]).columns.tolist()
    meta_cols = list(set(meta_cols + non_numeric))

    # FORCE LOG TRANSFORMATION ON TARGET (If it's raw price)
    if df[target].max() > 1.0:
        print("[!] Target appears to be Raw Price. Converting to Log Returns...")
        df[target] = np.log(df[target] / df[target].shift(1))
        df = df.dropna()

    # FORCE SCALING ON FEATURES
    # If your new script fetched 'raw' values instead of 'Z-scores'
    cols_to_scale = [c for c in df.columns if c not in meta_cols]
    df[cols_to_scale] = (df[cols_to_scale] - df[cols_to_scale].mean()) / (df[cols_to_scale].std() + 1e-9)

    # --- 0. Rolling Window Slicing ---
    if 'date_t' in df.columns:
        df['date_t'] = pd.to_datetime(df['date_t'])
        latest_date = df['date_t'].max()
        start_date = latest_date - pd.Timedelta(days=days)
        
        # Slicing the data
        df = df[df['date_t'] >= start_date].copy()
        print(f"[*] Sliced data for the last {days} days ({start_date.date()} to {latest_date.date()})")
        print(f"[*] Remaining samples: {len(df)}")
        
        if len(df) < 50:
            print("[!] Warning: Very few samples remaining after slicing. Results may be unstable.")

    # --- 1. Prepare Feature Sets ---
    all_features = [c for c in df.columns if c not in meta_cols]
    
    # Separate 'Context' (Daily/Engineered) from 'Lags' (h000...h072)
    # VIF is only stable/meaningful on the Context features.
    context_features = [c for c in all_features if not c.startswith('h0')]
    
    X = df[all_features]
    y = df[target]

    # Scaling is mandatory for LASSO and VIF accuracy
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=all_features)

    # --- 2. Stage 1: VIF (Contextual Multicollinearity) ---
    print(f"[*] Stage 1: Analyzing VIF on {len(context_features)} context features...")
    X_vif = X_scaled[context_features]
    
    # We drop features one-by-one until VIF thresholds are met
    vif_drop_list = []
    current_vif_features = list(context_features)
    
    while True:
        if not current_vif_features: break
        X_temp = X_scaled[current_vif_features]
        vifs = [variance_inflation_factor(X_temp.values, i) for i in range(X_temp.shape[1])]
        max_vif = max(vifs)
        if max_vif > vif_thresh:
            insignificant = current_vif_features[vifs.index(max_vif)]
            vif_drop_list.append(insignificant)
            current_vif_features.remove(insignificant)
        else:
            break
    
    print(f"[+] VIF pruned {len(vif_drop_list)} redundant context features.")

    # --- 3. Stage 2: LASSO (The Tie-Breaker) ---
    print(f"[*] Stage 2: Running LASSO across {len(all_features)} potential features...")
    # Try this to force LASSO to pick SOMETHING
    lasso = Lasso(alpha=0.00001).fit(X_scaled, y)
    lasso_coefs = pd.Series(lasso.coef_, index=all_features)
    lasso_selected = lasso_coefs[lasso_coefs.abs() > 1e-6].index.tolist()
    
    print(f"[+] LASSO selected {len(lasso_selected)} candidates.")

    # --- 4. Stage 3: Regime Stability Check ---
    print("[*] Stage 3: Checking Stability across Volatility Regimes...")
    # Determine volatility column for splitting (prefer realized volatility)
    vol_col = 'h071_volatility'
    if vol_col not in df.columns:
        print("[!] Volatility column not found. Skipping Stage 3.")
        stable_features = lasso_selected
    else:
        median_vol = df[vol_col].median()
        high_vol_mask = df[vol_col] > median_vol
        low_vol_mask = ~high_vol_mask
        
        stable_features = []
        for feat in lasso_selected:
            # Correlation in both regimes
            c_high = df.loc[high_vol_mask, feat].corr(df.loc[high_vol_mask, target])
            c_low = df.loc[low_vol_mask, feat].corr(df.loc[low_vol_mask, target])
            
            # Fill NaNs with 0
            c_high = 0 if np.isnan(c_high) else c_high
            c_low = 0 if np.isnan(c_low) else c_low
            
            # DROP RULE: Sign Flip
            if (c_high * c_low) < 0:
                continue
            
            # DROP RULE: Massive Instability
            if abs(c_high - c_low) > stability_thresh:
                continue
                
            stable_features.append(feat)
    
    # --- 5. Final Synthesis ---
    # Intersection of LASSO-selected, VIF-clean, and Regime-stable
    final_features = {f: lasso_coefs[f] for f in stable_features if f not in vif_drop_list}
    
    print("\n" + "="*40)
    print(f"FINAL ROBUST FEATURE SET ({len(final_features)})")
    print("="*40)
    for f, weight in sorted(final_features.items()):
        print(f"{f:<30} | Weight: {weight:>10.6f}")
    
    return final_features

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Clean and optimize crypto features.")
    parser.add_argument("--input", required=True, help="Path to your binance_multiscale_flat.csv")
    parser.add_argument("--target", default="y_next_ret", help="Target column name")
    parser.add_argument("--vif", type=float, default=10.0, help="VIF threshold (default 10)")
    parser.add_argument("--stability", type=float, default=0.15, help="Correlation diff threshold")
    
    # Added New Argument
    parser.add_argument("--days", type=int, default=180, help="Number of recent days to analyze (e.g., 180 or 365)")

    args = parser.parse_args()
    
    best_features = optimize_features(
        csv_path=args.input, 
        target=args.target, 
        vif_thresh=args.vif, 
        stability_thresh=args.stability,
        days=args.days
    )
    
    # Save the feature list with weights for your training script
    if best_features:
        with open("selected_features.txt", "w") as f:
            for feat, weight in sorted(best_features.items(), key=lambda x: abs(x[1]), reverse=True):
                f.write(f"{feat} | Weight: {weight:.10f}\n")
        print(f"\n[!] Success. {len(best_features)} features saved to 'selected_features.txt'")

        # python feature_optimizer.py --input "../../datafetching/ethusdt_multiscale_flat.csv" --days 390 