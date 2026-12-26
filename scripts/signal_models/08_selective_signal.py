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
# 2. Create target (next-day direction)
# -----------------------------
df['target'] = (df['close'].shift(-1) > df['close']).astype(int)

# -----------------------------
# 3. Selective momentum signal
# -----------------------------
THRESHOLD = 0.5  # percent
df['trade_signal'] = df['change_pct'].abs() > THRESHOLD

# Direction prediction = momentum direction
df['prediction'] = (df['change_pct'] > 0).astype(int)

# -----------------------------
# 4. Drop last row (no target)
# -----------------------------
df = df.iloc[:-1].dropna()

# -----------------------------
# 5. Same dates as 02_data_splitting.py
# -----------------------------
val = df[(df['date'] >= '2022-01-01') & (df['date'] <= '2023-12-31')]
test = df[df['date'] >= '2024-01-01']

# -----------------------------
# 6. Evaluate ONLY traded days
# -----------------------------
print("Selective Momentum Results")
print("--------------------------")
for name, part in [("Validation", val), ("Test", test)]:
    trades = part[part['trade_signal']]
    accuracy = accuracy_score(trades['target'], trades['prediction'])
    print(f"{name}")
    print(f"  Accuracy      : {accuracy:.4f}")
    print(f"  Always 'up'   : {trades['target'].mean():.4f}  (same days)")
    print(f"  Trades taken  : {len(trades)} / {len(part)} ({len(trades) / len(part):.2%})")

# -----------------------------
# 7. Save the forecasts for the dashboard
# -----------------------------
both = pd.concat([val, test])
both = both[both['trade_signal']]
pd.DataFrame({
    'date': both['date'],
    'actual': both['target'],
    'forecast': both['prediction']
}).to_csv("results/08_big_moves.csv", index=False)
