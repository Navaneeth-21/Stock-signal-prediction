import pandas as pd
from sklearn.metrics import accuracy_score

# Load feature splits
train = pd.read_csv("data/processed/NIFTY50_train_features.csv")
val   = pd.read_csv("data/processed/NIFTY50_val_features.csv")
test  = pd.read_csv("data/processed/NIFTY50_test_features.csv")

# ---------------------------
# Rule 0: Always guess "up"
# (every other rule or model has to beat this)
# ---------------------------
print("Always Up:")
print("Val Accuracy :", val['direction'].mean())
print("Test Accuracy:", test['direction'].mean())

# ---------------------------
# Rule 1: Momentum baseline
# ---------------------------
val_pred_mom = (val['return_1d'] > 0).astype(int)
test_pred_mom = (test['return_1d'] > 0).astype(int)

print("\nMomentum Baseline:")
print("Val Accuracy :", accuracy_score(val['direction'], val_pred_mom))
print("Test Accuracy:", accuracy_score(test['direction'], test_pred_mom))

# ---------------------------
# Rule 2: Trend baseline
# ---------------------------
val_pred_trend = (val['ma_ratio'] > 1).astype(int)
test_pred_trend = (test['ma_ratio'] > 1).astype(int)

print("\nTrend Baseline:")
print("Val Accuracy :", accuracy_score(val['direction'], val_pred_trend))
print("Test Accuracy:", accuracy_score(test['direction'], test_pred_trend))

# ---------------------------
# Save both rules' forecasts for the dashboard
# ---------------------------
both = pd.concat([val, test])
for name, forecast in [("momentum_rule", both['return_1d'] > 0), ("trend_rule", both['ma_ratio'] > 1)]:
    pd.DataFrame({
        'date': both['date'],
        'actual': both['direction'],
        'forecast': forecast.astype(int)
    }).to_csv(f"results/05_{name}.csv", index=False)
