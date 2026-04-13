import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.feature_selection import RFECV
from sklearn.metrics import classification_report
from sklearn.model_selection import TimeSeriesSplit
import joblib

# 1. Setup Data & Feature Transformation
df = pd.read_csv("../datafetching/eth_24h_training_data.csv").sort_values('date_t').reset_index(drop=True)
df['date_t'] = pd.to_datetime(df['date_t'])

# --- 1. THE TOP 50 SELECTOR ---
def get_top_n_features(feature_file="../datafeaturestudy/linearcorrelationmatrix/selected_features.txt", n=60):
    feature_data = []
    with open(feature_file, 'r') as f:
        for line in f:
            if '|' in line:
                name, weight = line.split('|')
                feature_data.append({
                    'name': name.strip(),
                    'weight': abs(float(weight.strip().split()[-1])) # Get absolute weight
                })
    
    # Sort by weight and take top N
    feat_df = pd.DataFrame(feature_data).sort_values('weight', ascending=False)
    
    # CRITICAL: Drop Data Leakage (h071_close)
    top_n = feat_df[feat_df['name'] != 'h071_close'].head(n)['name'].tolist()
    return top_n

features = get_top_n_features(n=60)
print(f"[*] Testing with Top {len(features)} Highest-Impact Features.")

def transform_to_relative(data):
    """Converts raw price columns to relative % changes from 'now' (h071)"""
    new_df = data.copy()
    close_cols = [col for col in new_df.columns if "_close" in col]
    # We use h071_close as our 'anchor' (the current price)
    for col in close_cols:
        if col != "h071_close":
            new_col_name = col.replace("_close", "_rel_change")
            new_df[new_col_name] = (new_df["h071_close"] / new_df[col]) - 1
            new_df.drop(columns=[col], inplace=True)
    return new_df

df = transform_to_relative(df)

# 2. Load Features (Ensuring we use the new _rel_change names)
with open('../datafeaturestudy/linearcorrelationmatrix/selected_features.txt', 'r') as f:
    raw_features = []
    for line in f:
        line = line.strip().rstrip('.') # Clean trailing whitespace and dots
        if not line or line.startswith("#"):
            continue
        feat = line.split('|')[0].strip()
        raw_features.append(feat)
    
    # Map _close to _rel_change if needed
    features = [f.replace("_close", "_rel_change") for f in raw_features]

# Only keep features that actually exist in the transformed dataframe
features = [f for f in features if f in df.columns]
print(f"[*] Loaded {len(features)} valid features for training.")



# --- 2. THE 3-STAGE COMMITTEE ARCHITECTURE ---
def train_3stage_committee_pipeline(X_train, y_train):
    # --- STAGE 1: THE SCOUT ---
    scout = LinearRegression()
    scout.fit(X_train, y_train)
    scout_preds = scout.predict(X_train)
    
    # --- STAGE 2: THE AUDITOR ---
    FEE_WALL = 0.0002 
    meta_target = (
        (np.sign(scout_preds) == np.sign(y_train)) & 
        (np.abs(y_train) > FEE_WALL)
    ).astype(int)
    
    X_meta_train = np.column_stack([X_train, scout_preds])
    
    auditor = LogisticRegression(max_iter=1000)
    auditor.fit(X_meta_train, meta_target)
    auditor_probs = auditor.predict_proba(X_meta_train)[:, 1]
    
    # --- STAGE 3: THE JUDGE ---
    X_final_train = np.column_stack([X_meta_train, auditor_probs])
    
    judge = RandomForestClassifier(
        n_estimators=200,
        max_depth=7,
        max_features='sqrt',
        min_samples_leaf=20,
        max_samples=0.7,
        random_state=42,
        n_jobs=-1
    )
    judge.fit(X_final_train, meta_target)
    
    return scout, auditor, judge

def generate_3stage_committee_signals(X_test, scout, auditor, judge, prob_threshold=0.60):
    # --- STAGE 1: THE SCOUT (Direction) ---
    # Linear Regression predicts the raw return magnitude and direction
    scout_preds = scout.predict(X_test)
    
    # --- STAGE 2: THE AUDITOR (Baseline Probability) ---
    # Logistic Regression looks at the features + Scout's prediction
    X_meta_test = np.column_stack([X_test, scout_preds])
    # Auditor outputs the probability that this specific trade is a "winner"
    auditor_probs = auditor.predict_proba(X_meta_test)[:, 1]
    
    # --- STAGE 3: THE JUDGE (The Execution Gate) ---
    # Random Forest looks at features + Scout's prediction + Auditor's probability
    X_final_test = np.column_stack([X_meta_test, auditor_probs])
    
    # Judge provides the final confidence score (0.0 to 1.0)
    final_confidence = judge.predict_proba(X_final_test)[:, 1]
    
    # --- FINAL SIGNAL ASSEMBLY ---
    signals = []
    for i in range(len(scout_preds)):
        # Only pull the trigger if the Judge's confidence clears your bar
        if final_confidence[i] >= prob_threshold:
            # 1 for Long, -1 for Short
            side = 1 if scout_preds[i] > 0 else -1
            signals.append(side)
        else:
            # 0 for No Trade (Stay in Cash)
            signals.append(0)
            
    return np.array(signals), final_confidence, auditor_probs

def calculate_metrics(returns):
    clean_rets = np.clip(returns, -0.10, 0.10)
    mean_ret = clean_rets.mean()
    std_ret = clean_rets.std()
    sharpe = (mean_ret / (std_ret + 1e-9)) * np.sqrt(365 * 24)
    
    downside_rets = clean_rets[clean_rets < 0]
    downside_std = downside_rets.std() if len(downside_rets) > 0 else 1e-9
    sortino = (mean_ret / (downside_std + 1e-9)) * np.sqrt(365 * 24)
    
    cum_equity = np.cumsum(clean_rets) 
    peak = np.maximum.accumulate(cum_equity)
    drawdown = cum_equity - peak
    max_dd = np.min(drawdown) 
    
    profit_factor = clean_rets[clean_rets > 0].sum() / (abs(clean_rets[clean_rets < 0].sum()) + 1e-9)
    return sharpe, sortino, max_dd, profit_factor

# --- 4. WALK-FORWARD VALIDATION ---
def run_walk_forward(df, features, n_splits=4):
    tscv = TimeSeriesSplit(n_splits=n_splits)
    all_fold_metrics = []
    
    print(f"[*] Starting {n_splits}-Fold Walk-Forward Validation...")
    print("="*45)
    
    for fold, (train_index, test_index) in enumerate(tscv.split(df)):
        fold_train = df.iloc[train_index].copy()
        fold_test = df.iloc[test_index].copy()
        
        # Filter outliers
        ret_std = fold_train['y_next_ret'].std()
        fold_train = fold_train[fold_train['y_next_ret'].abs() < (3 * ret_std)].copy()
        
        X_train = fold_train[features].values
        y_train = fold_train['y_next_ret'].values

        scout_model, auditor_model, judge_model = train_3stage_committee_pipeline(X_train, y_train)

        # Predict for the test fold using 3-Stage logic
        X_test = fold_test[features].values
        final_signals, final_confidence, auditor_probs = generate_3stage_committee_signals(X_test, scout_model, auditor_model, judge_model, prob_threshold=0.60)
        
        # Track predictions for metrics
        fold_test['scout_pred'] = scout_model.predict(X_test)
        fold_test['final_confidence'] = final_confidence
        fold_test['auditor_probs'] = auditor_probs
        fold_test['pred_score'] = final_signals
        fold_test['final_signal'] = final_signals

        # Metrics for report: Auditor / Judge Correlation
        correlation = np.corrcoef(auditor_probs, final_confidence)[0, 1]
        print(f"    - Committee Correlation: {correlation:.4f}")

        if correlation > 0.90:
            print("    [!] Warning: Judge is just a 'Yes-Man'. Consider reducing max_depth.")
        elif 0.60 <= correlation <= 0.85:
            print("    [*] Optimal: The Committee is healthily disagreeing.")
        else:
            print("    [?] Caution: The Judge is ignoring the Auditor. Check feature importance.")

        # Rolling Accuracy Flip
        fold_test['is_correct'] = (np.sign(fold_test['final_signal']) == np.sign(fold_test['y_next_ret'])).astype(int)
        fold_test['rolling_acc'] = fold_test['is_correct'].shift(1).rolling(100).mean().fillna(0.5)
        fold_test['dynamic_flip'] = 1
        fold_test.loc[fold_test['rolling_acc'] < 0.48, 'dynamic_flip'] = -1
        fold_test['final_signal'] = fold_test['final_signal'] * fold_test['dynamic_flip']
        
        # Position Sizing
        target_vol = 0.02 
        fold_test['pos_size'] = (target_vol / (fold_test['h071_volatility'] + 1e-9)).clip(0.01, 1.0) * 0.1
        
        # Returns and Fees
        MAKER_FEE, TAKER_FEE, LEVERAGE_SCALER = 0.0002, 0.0005, 0.25
        raw_trade_ret = (fold_test['final_signal'] * fold_test['y_next_ret']).clip(lower=-0.025)
        fold_test['strat_ret'] = raw_trade_ret * fold_test['pos_size']

        # Regime Switcher (PnL Based)
        fold_test['recent_pnl'] = fold_test['strat_ret'].shift(1).rolling(50).sum().fillna(0)
        fold_test['regime_multiplier'] = 1
        fold_test.loc[fold_test['recent_pnl'] < 0, 'regime_multiplier'] = -1
        fold_test['final_signal'] = fold_test['final_signal'] * fold_test['regime_multiplier']
        
        # Recompute net returns
        raw_trade_ret = (fold_test['final_signal'] * fold_test['y_next_ret']).clip(lower=-0.025)
        fold_test['strat_ret'] = raw_trade_ret * fold_test['pos_size']
        
        # Transaction Costs
        fold_test['prev_signal'] = fold_test['final_signal'].shift(1).fillna(0)
        is_entry = (fold_test['prev_signal'] == 0) & (fold_test['final_signal'] != 0)
        is_exit  = (fold_test['prev_signal'] != 0) & (fold_test['final_signal'] == 0)
        is_flip  = (fold_test['prev_signal'] != 0) & (fold_test['final_signal'] != 0) & (fold_test['prev_signal'] != fold_test['final_signal'])
        
        fold_test['commission_cost'] = 0.0
        fold_test.loc[is_entry, 'commission_cost'] = MAKER_FEE
        fold_test.loc[is_exit,  'commission_cost'] = TAKER_FEE
        fold_test.loc[is_flip,  'commission_cost'] = MAKER_FEE + TAKER_FEE
        
        fold_test['net_strat_ret'] = (fold_test['strat_ret'] * LEVERAGE_SCALER) - fold_test['commission_cost']

        # Circuit Breaker
        fold_test['equity_curve'] = (1 + fold_test['net_strat_ret']).cumprod()
        fold_test['equity_ma'] = fold_test['equity_curve'].rolling(100).mean().fillna(1.0)
        fold_test['active_regime'] = (fold_test['equity_curve'] >= fold_test['equity_ma']).astype(int).shift(1).fillna(1)
        fold_test['net_strat_ret'] = fold_test['net_strat_ret'] * fold_test['active_regime']
        
        # Metrics Print
        super_trades = fold_test[fold_test['final_signal'] != 0]
        if len(super_trades) > 0:
            sharpe, sortino, max_dd, pf = calculate_metrics(super_trades['net_strat_ret'])
            acc = np.mean((super_trades['pred_score'] > 0) == (super_trades['y_next_ret'] > 0))
            avg_net_ret = super_trades['net_strat_ret'].sum() / len(super_trades)
        else:
            sharpe, sortino, max_dd, pf, acc, avg_net_ret = 0, 0, 0, 0, 0, 0
            
        all_fold_metrics.append(sharpe)
        test_start, test_end = fold_test['date_t'].min(), fold_test['date_t'].max()
        trades_per_day = fold_test['final_signal'].abs().sum() / ((test_end - test_start).days or 1)
        
        print(f"FOLD {fold+1} | {test_start.date()} -> {test_end.date()}")
        print(f"    - Sharpe: {sharpe:.2f} | MaxDD: {max_dd:.2%} | Acc: {acc:.2%}")
        print(f"    - Avg Daily Trades: {trades_per_day:.2f} | Avg Net Ret: {avg_net_ret:.4%}")
        
        fold_test['equity_change'] = fold_test['net_strat_ret'] * 10 
        fold_test['cumulative_equity'] = (1 + fold_test['equity_change']).cumprod()
        peak = fold_test['cumulative_equity'].cummax()
        real_max_dd = ((fold_test['cumulative_equity'] - peak) / peak).min()
        print(f"    - REAL Account MaxDD: {real_max_dd * 100:.2f}% (10x Lev)")
        print("-" * 30)

    avg_sharpe = np.mean(all_fold_metrics)
    print(f"\n[*] WALK-FORWARD AVG SHARPE: {avg_sharpe:.2f}")
    print("="*45)
    return all_fold_metrics

# Execute Walk-Forward
run_walk_forward(df, features)

# Final Training on Full Dataset
print(f"[*] Training final 3-Stage Committee Pipeline on {len(df)} samples...")
X_full = df[features].values
y_full = df['y_next_ret'].values

scout_model, auditor_model, judge_model = train_3stage_committee_pipeline(X_full, y_full)

# Save Committee
joblib.dump(scout_model, "committee_scout.pkl")
joblib.dump(auditor_model, "committee_auditor.pkl")
joblib.dump(judge_model, "committee_judge.pkl")
print("[!] Success. Committee models saved.")



# import pandas as pd
# import numpy as np
# from sklearn.ensemble import RandomForestRegressor
# from sklearn.metrics import mean_squared_error, classification_report
# import joblib

# # the df is the raw data fetched from the api then in the features you type the optimized features that was picked when the features optimization was done raw data
# # 1. Setup Data
# # Ensure your CSV has 'date_t', 'close', and the 69 features
# df = pd.read_csv("../../datafetching/eth_24h_training_data.csv").sort_values('date_t').reset_index(drop=True)

# # 2. Load Features
# # Loading from text file
# with open('selected_features.txt', 'r') as f:
#     features = [line.strip() for line in f if line.strip() and not line.startswith("#")]

# # 2. Train/Test Split (80/20)
# split_idx = int(len(df) * 0.8)
# train_df = df.iloc[:split_idx]
# test_df = df.iloc[split_idx:].copy()

# # 3. Train the Model
# print(f"[*] Training on {len(train_df)} hours with {len(features)} features...")
# model = RandomForestRegressor(n_estimators=200, max_depth=12, min_samples_leaf=5, n_jobs=-1, random_state=42)
# model.fit(train_df[features], train_df['y_next_ret'])

# # 4. Feature Importances
# importances = pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)
# print("\n" + "-"*30)
# print("TOP 10 FEATURE IMPORTANCES")
# print("-" * 30)
# print(importances.head())
# print("-" * 30)

# # 5. Predict and Calculate Strategy Returns
# # We assume we take a position (Long if pred > 0, Short if pred < 0)
# test_df['pred_ret'] = model.predict(test_df[features])
# test_df['strat_ret'] = np.sign(test_df['pred_ret']) * test_df['y_next_ret']

# # 5. Calculate Advanced Metrics
# def calculate_metrics(returns):
#     # Annualized Sharpe (Hourly data)
#     sharpe = (returns.mean() / (returns.std() + 1e-9)) * np.sqrt(365 * 24)
    
#     # Sortino Ratio (Downside deviation only)
#     downside_returns = returns[returns < 0]
#     sortino = (returns.mean() / (downside_returns.std() + 1e-9)) * np.sqrt(365 * 24)
    
#     # Max Drawdown
#     cum_rets = (1 + returns).cumprod()
#     peak = cum_rets.cummax()
#     drawdown = (cum_rets - peak) / peak
#     max_dd = drawdown.min()
    
#     # Profit Factor
#     gross_profit = returns[returns > 0].sum()
#     gross_loss = abs(returns[returns < 0].sum())
#     profit_factor = gross_profit / (gross_loss + 1e-9)
    
#     return sharpe, sortino, max_dd, profit_factor

# sharpe, sortino, max_dd, pf = calculate_metrics(test_df['strat_ret'])

# # 6. Output Results
# print("\n" + "="*40)
# print("FINAL MODEL PERFORMANCE (NO STOP LOSS)")
# print("="*40)
# print(f"Annualized Sharpe:   {sharpe:.2f}")
# print(f"Sortino Ratio:       {sortino:.2f}")
# print(f"Max Drawdown:        {max_dd:.2%}")
# print(f"Profit Factor:       {pf:.2f}")
# print(f"Directional Acc:     {np.mean((test_df['pred_ret'] > 0) == (test_df['y_next_ret'] > 0)):.2%}")

# print("\n" + "-"*40)
# print("CLASSIFICATION REPORT (Directional Sign)")
# print("-"*40)
# y_true_dir = (test_df['y_next_ret'] > 0).astype(int)
# y_pred_dir = (test_df['pred_ret'] > 0).astype(int)
# print(classification_report(y_true_dir, y_pred_dir, target_names=["Short/Flat", "Long"]))
# print("="*40)

# # Save the model
# joblib.dump(model, "eth_24h_final_69.pkl")