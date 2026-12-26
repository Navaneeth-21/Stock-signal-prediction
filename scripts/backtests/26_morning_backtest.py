# Can the 09:00 forecast be traded?
# It is ready just before the market opens, so the earliest possible trade is at the opening price.
# By then, the jump from the previous close to the open has already happened.

import numpy as np
import pandas as pd

from backtest_tools import performance, run_backtest

COSTS = [0, 0.0005, 0.0015]   # price of a full buy and sell; 0.15% is what scripts 17 to 22 use
PERIODS = {
    "2012-2023": ("2012", "2023", "used to choose the model"),
    "2024 on": ("2024", None, "not used for any choice"),
}

# -------------------------------------------------
# 1. LOAD FORECASTS AND WHAT HAPPENED
# -------------------------------------------------
data = pd.read_csv("data/morning/morning_dataset.csv", parse_dates=['date'], index_col='date')
forecasts = pd.read_csv("results/25_morning_forecast.csv", parse_dates=['date'], index_col='date')
df = data.loc[forecasts.index, ['full_day_return', 'overnight_gap', 'open_to_close']].copy()
df['chance_up'] = forecasts['Average of both']

# From today's open to the next session's open
df['open_to_open'] = (1 + df['open_to_close']) * (1 + df['overnight_gap'].shift(-1).fillna(0)) - 1

# -------------------------------------------------
# 2. TWO WAYS TO USE THE FORECAST
# -------------------------------------------------
# Day trade: buy at the open if up is at least 60% likely, sell short if down is, and close out the same day
df['day_trade'] = np.where(df['chance_up'] >= 0.60, 1, np.where(df['chance_up'] <= 0.40, -1, 0))

# Step aside: stay invested, but be out from this open to the next one when up is less than 50% likely
df['invested'] = (df['chance_up'] >= 0.50).astype(float)

# -------------------------------------------------
# 3. RESULTS
# -------------------------------------------------
print("\nTRADING THE 09:00 FORECAST")
print("--------------------------")
moves, results, growth = [], [], []
for name, (first, last, note) in PERIODS.items():
    part = df.loc[first:last]
    trades = part[part['day_trade'] != 0]
    times_bought = int(((part['invested'] == 1) & (part['invested'].shift(1, fill_value=0) == 0)).sum())
    print(f"\n{name} ({note}): {part.index[0].date()} to {part.index[-1].date()}, {len(part)} days")

    before_open = (trades['day_trade'] * trades['overnight_gap']).mean()
    after_open = (trades['day_trade'] * trades['open_to_close']).mean()
    moves.append({'Period': name, 'Days': len(trades), 'Before the open': before_open, 'After the open': after_open})
    print(f"Average move in the forecast direction on the {len(trades)} days it was at least 60% sure:")
    print(f"  at the open, before you can trade : {before_open:+.3%}")
    print(f"  after the open, still tradable    : {after_open:+.3%}")

    rows = {}
    for cost in COSTS:
        # strategy: (daily returns, number of trades)
        strategies = {
            'Buy and hold the index': (part['open_to_open'], 1),
            'Day trade': (part['day_trade'] * part['open_to_close'] - part['day_trade'].abs() * cost, len(trades)),
            'Step aside on weak days': (run_backtest(part['invested'], part['open_to_open'], cost), times_bought),
        }
        for strategy, (returns, count) in strategies.items():
            summary = {**performance(returns), 'Trades': count}
            results.append({'Period': name, 'Cost': cost, 'Strategy': strategy, **summary})
            label = strategy if strategy.startswith('Buy') else f"{strategy}, cost {cost:.2%}"
            rows[label] = summary
        growth.append(pd.DataFrame(
            {strategy: 100 * (1 + returns).cumprod() for strategy, (returns, _) in strategies.items()}
        ).assign(Period=name, Cost=cost))
    print(pd.DataFrame(rows).T.sort_index(key=lambda names: names.str.split(',').str[0], kind='stable').to_string())

# -------------------------------------------------
# 4. SAVE FOR THE DASHBOARD
# -------------------------------------------------
pd.DataFrame(moves).to_csv("results/26_move_before_and_after_open.csv", index=False)
pd.DataFrame(results).to_csv("results/26_trading_results.csv", index=False)
pd.concat(growth).to_csv("results/26_growth_of_100.csv")
