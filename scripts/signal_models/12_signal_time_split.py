import pandas as pd

# -----------------------------
# Load signal-only dataset
# -----------------------------
df = pd.read_csv("data/signals/signal_only_dataset.csv")
df['date'] = pd.to_datetime(df['date'])
df = df.sort_values('date')

# -----------------------------
# Time-based split (same dates as 02_data_splitting.py)
# -----------------------------
train_df = df[df['date'] <= '2021-12-31']
val_df = df[(df['date'] >= '2022-01-01') & (df['date'] <= '2023-12-31')]
test_df = df[df['date'] >= '2024-01-01']

# -----------------------------
# Save splits
# -----------------------------
train_df.to_csv("data/signals/signal_train_raw.csv", index=False)
val_df.to_csv("data/signals/signal_val_raw.csv", index=False)
test_df.to_csv("data/signals/signal_test_raw.csv", index=False)

print("Signal dataset split completed")
print("Train:", len(train_df))
print("Val  :", len(val_df))
print("Test :", len(test_df))
