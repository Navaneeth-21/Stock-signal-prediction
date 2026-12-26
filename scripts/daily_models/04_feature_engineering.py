import pandas as pd

def add_features(df):
    df = df.sort_values('date').reset_index(drop=True)

    df['return_1d'] = df['close'].pct_change()
    df['return_2d'] = df['close'].pct_change(2)
    df['return_5d'] = df['close'].pct_change(5)

    df['ma_5'] = df['close'].rolling(5).mean()
    df['ma_10'] = df['close'].rolling(10).mean()
    df['ma_ratio'] = df['ma_5'] / df['ma_10']

    df['volatility_5'] = df['return_1d'].rolling(5).std()

    # The last day has no next day yet, so it gets no label and is dropped
    next_close = df['close'].shift(-1)
    df['direction'] = (next_close > df['close']).where(next_close.notna())

    df = df.dropna().reset_index(drop=True)
    df['direction'] = df['direction'].astype(int)
    return df

# Load splits
train = pd.read_csv("data/processed/NIFTY50_train.csv")
val   = pd.read_csv("data/processed/NIFTY50_val.csv")
test  = pd.read_csv("data/processed/NIFTY50_test.csv")

# Apply features to the joined history, then split again by date. Done split by
# split, each one would lose its first 9 days and mislabel its last day.
full = add_features(pd.concat([train, val, test]))
train = full[full['date'].isin(train['date'])]
val   = full[full['date'].isin(val['date'])]
test  = full[full['date'].isin(test['date'])]

# Save
train.to_csv("data/processed/NIFTY50_train_features.csv", index=False)
val.to_csv("data/processed/NIFTY50_val_features.csv", index=False)
test.to_csv("data/processed/NIFTY50_test_features.csv", index=False)

print("✅ Features added to existing splits")
