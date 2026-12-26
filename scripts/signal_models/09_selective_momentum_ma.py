import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score

# -----------------------------
# 1. Load cleaned data
# -----------------------------
df = pd.read_csv("data/processed/NIFTY50_cleaned.csv")
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date')

# -----------------------------
# 2. Create target
# -----------------------------
df['target'] = (df['close'].shift(-1) > df['close']).astype(int)

# -----------------------------
# 3. Indicators
# -----------------------------
df['ma_5'] = df['close'].rolling(5).mean()
df['ma_10'] = df['close'].rolling(10).mean()

# -----------------------------
# 4. Selective signal
# -----------------------------
THRESHOLD = 0.5

momentum = df['change_pct'].abs() > THRESHOLD
trend_up = df['close'] > df['ma_10']

df['trade_signal'] = momentum & trend_up
df['prediction'] = (df['change_pct'] > 0).astype(int)

# -----------------------------
# 5. Clean (the last row has no target)
# -----------------------------
df = df.iloc[:-1].dropna()

# -----------------------------
# 6. Same dates as 02_data_splitting.py
# -----------------------------
val = df[(df['date'] >= '2022-01-01') & (df['date'] <= '2023-12-31')]
test = df[df['date'] >= '2024-01-01']

# -----------------------------
# 7. Evaluate
# -----------------------------
print("Selective Momentum + MA Results")
print("-------------------------------")
for name, part in [("Validation", val), ("Test", test)]:
    trades = part[part['trade_signal']]
    accuracy = accuracy_score(trades['target'], trades['prediction'])
    print(f"{name}")
    print(f"  Accuracy      : {accuracy:.4f}")
    print(f"  Always 'up'   : {trades['target'].mean():.4f}  (same days)")
    print(f"  Trades taken  : {len(trades)} / {len(part)} ({len(trades) / len(part):.2%})")

# -----------------------------
# 8. Save the forecasts for the dashboard
# -----------------------------
both = pd.concat([val, test])
both = both[both['trade_signal']]
pd.DataFrame({
    'date': both['date'],
    'actual': both['target'],
    'forecast': both['prediction']
}).to_csv("results/09_big_moves_uptrend.csv", index=False)
