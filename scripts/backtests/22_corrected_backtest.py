# Corrected backtest of the six trading ideas in scripts 16 to 21.
#
# What went wrong there, and what happens here instead:
# 1. They multiplied each signal by the return that led UP TO it.
#    Here, a position taken at today's close earns the NEXT day's return.
# 2. They only loaded signal days, so the signal could never switch off.
#    Here, every trading day is included.
# 3. They scaled the Sharpe ratio as if there were 252 rows a year, but had about 40.
#    Here, there really is one row per trading day.

import numpy as np
import pandas as pd

from backtest_tools import performance, run_backtest

COST = 0.0015   # 0.15% for a full buy and sell

# -------------------------------------------------
# 1. LOAD EVERY TRADING DAY AND MARK THE SIGNAL DAYS
# -------------------------------------------------
df = pd.read_csv("data/processed/NIFTY50_cleaned.csv", parse_dates=['date'])
df = df.sort_values('date').reset_index(drop=True)
signal_days = pd.read_csv("data/signals/signal_only_dataset.csv", parse_dates=['date'])

df['signal'] = df['date'].isin(signal_days['date'])
df['return_1d'] = df['close'].pct_change()
df['previous_return'] = df['return_1d'].shift(1)
df['next_return'] = df['return_1d'].shift(-1)
df['ma_5'] = df['close'].rolling(5).mean()
df['volatility_5'] = ((df['high'] - df['low']) / df['close']).rolling(5).mean()
df['momentum_strength'] = df['change_pct'].abs()

# Same position sizing as scripts 16 to 20
df['position_size'] = np.clip(
    0.6
    + 0.2 * df['momentum_strength']
    + 0.2 * df['volatility_5'],
    0.5,
    2.0
)

# Test period, same dates as 02_data_splitting.py
df = df[df['date'] >= '2024-01-01'].dropna().reset_index(drop=True)


# -------------------------------------------------
# 2. HOLDING FOR SEVERAL DAYS
# -------------------------------------------------
def hold_while_signal_lasts(entry):
    """Enter on an entry day, keep that size, and leave when the signal switches off."""
    position = np.zeros(len(df))
    for i in range(len(df)):
        if not df['signal'][i]:
            continue
        if i > 0 and position[i - 1] > 0:
            position[i] = position[i - 1]
        elif entry[i]:
            position[i] = df['position_size'][i]
    return pd.Series(position)


# -------------------------------------------------
# 3. THE SIX IDEAS
# -------------------------------------------------
one_day = df['signal'] * df['position_size']
up_after_down = (df['return_1d'] > 0) & (df['previous_return'] <= 0)
strong_momentum = (df['momentum_strength'] > 0.5) & (df['close'] > df['ma_5'])
soft_entry = (df['momentum_strength'] > 0) | (df['close'] > df['ma_5'])

ideas = {
    "16 Signal days, no costs": (one_day, 0),
    "17 Signal days, with costs": (one_day, COST),
    "18 Hold while the signal lasts": (hold_while_signal_lasts(df['signal']), COST),
    "19 Enter on an up day after a down day": (hold_while_signal_lasts(up_after_down), COST),
    "20 Enter on strong momentum": (hold_while_signal_lasts(strong_momentum), COST),
    "21 Full size on signal days, 0.3 otherwise": (soft_entry * np.where(df['signal'], 1.0, 0.3), COST),
    "Buy and hold the index": (pd.Series(1.0, index=df.index), COST),
}

# -------------------------------------------------
# 4. RESULTS
# -------------------------------------------------
rows = {}
for name, (position, cost) in ideas.items():
    rows[name] = performance(run_backtest(position, df['next_return'], cost))
    rows[name]['Trades'] = int(((position > 0) & (position.shift(1, fill_value=0) == 0)).sum())
    rows[name]['Days invested'] = f"{(position > 0).mean():.0%}"

print("\nCORRECTED BACKTEST")
print("------------------")
print(f"{df['date'].min().date()} to {df['date'].max().date()}, {len(df)} trading days, {df['signal'].sum()} signal days\n")
table = pd.DataFrame(rows).T
print(table.to_string())

signal_gain = df.loc[df['signal'], 'next_return'].mean()
print(f"\nAverage gain the day after a signal: {signal_gain:+.3%}")
print(f"Cost of one trade                  : {COST:.3%}")

# Save for the dashboard
table.to_csv("results/22_signal_backtest.csv", index_label='Idea')
