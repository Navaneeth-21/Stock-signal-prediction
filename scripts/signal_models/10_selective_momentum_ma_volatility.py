import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score

# -----------------------------
# Load data
# -----------------------------
df = pd.read_csv("data/processed/NIFTY50_cleaned.csv")
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date')

# -----------------------------
# Target
# -----------------------------
df['target'] = (df['close'].shift(-1) > df['close']).astype(int)

# -----------------------------
# Indicators
# -----------------------------
df['ma_5'] = df['close'].rolling(5).mean()
df['ma_10'] = df['close'].rolling(10).mean()

df['daily_range'] = (df['high'] - df['low']) / df['close']
df['volatility'] = df['daily_range'].rolling(5).mean()

# -----------------------------
# Filters
# -----------------------------
MOMENTUM_TH = 0.5 # percent
# Cut-off taken from the training years only, so the test years can't influence it
VOL_MAX = df.loc[df['date'] <= '2021-12-31', 'volatility'].quantile(0.7)

momentum = df['change_pct'].abs() > MOMENTUM_TH
trend = df['close'] > df['ma_10']
vol_ok = df['volatility'] < VOL_MAX

df['trade_signal'] = momentum & trend & vol_ok
df['prediction'] = (df['change_pct'] > 0).astype(int)

# -----------------------------
# Clean (the last row has no target)
# -----------------------------
df = df.iloc[:-1].dropna()

# -----------------------------
# Split (same dates as 02_data_splitting.py)
# -----------------------------
val = df[(df['date'] >= '2022-01-01') & (df['date'] <= '2023-12-31')]
test = df[df['date'] >= '2024-01-01']

# -----------------------------
# Evaluate
# -----------------------------
print("Selective Momentum + MA + Volatility")
print("-----------------------------------")
for name, part in [("Validation", val), ("Test", test)]:
    trades = part[part['trade_signal']]
    accuracy = accuracy_score(trades['target'], trades['prediction'])
    print(f"{name}")
    print(f"  Accuracy      : {accuracy:.4f}")
    print(f"  Always 'up'   : {trades['target'].mean():.4f}  (same days)")
    print(f"  Trades taken  : {len(trades)} / {len(part)} ({len(trades) / len(part):.2%})")

# -----------------------------
# Save the forecasts for the dashboard
# -----------------------------
both = pd.concat([val, test])
both = both[both['trade_signal']]
pd.DataFrame({
    'date': both['date'],
    'actual': both['target'],
    'forecast': both['prediction']
}).to_csv("results/10_big_moves_uptrend_calm.csv", index=False)
