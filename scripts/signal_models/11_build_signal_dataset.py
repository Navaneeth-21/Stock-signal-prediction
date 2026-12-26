import pandas as pd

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

# Returns have to be calculated here, while every trading day is still present
df['return_1d'] = df['close'].pct_change()
df['return_3d'] = df['close'].pct_change(3)
df['return_5d'] = df['close'].pct_change(5)

# -----------------------------
# Signal rules (LOCKED)
# -----------------------------
momentum = df['change_pct'].abs() > 0.5
trend = df['close'] > df['ma_10']

# Cut-off taken from the training years only, so the test years can't influence it
vol_max = df.loc[df['date'] <= '2021-12-31', 'volatility'].quantile(0.7)
vol_ok = df['volatility'] < vol_max

df['trade_signal'] = momentum & trend & vol_ok

# -----------------------------
# Build signal dataset (the last row has no target)
# -----------------------------
df = df.iloc[:-1]
signal_df = df[df['trade_signal']].dropna()

# -----------------------------
# Save
# -----------------------------
signal_df.to_csv("data/signals/signal_only_dataset.csv", index=False)

print("Signal-only dataset created")
print("Rows :", len(signal_df))
    