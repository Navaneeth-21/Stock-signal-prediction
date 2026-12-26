# Builds one row per NIFTY session with everything that was known at 09:00 India time.
# The timing rules and the features are explained in morning_model.py.

import sys

import pandas as pd

from morning_model import build_dataset, overnight_moves

MARKETS = [
    "banknifty", "india_vix",
    "sp500", "nasdaq", "us_vix", "emerging_etf", "icici_us", "hdfc_us", "infosys_us",
    "nikkei", "kospi", "hangseng",
]


def read(path):
    return pd.read_csv(path, parse_dates=['date'], index_col='date').sort_index()


# -------------------------------------------------
# 1. NIFTY: the project's own file, extended with Yahoo before and after it
# -------------------------------------------------
own = read("data/processed/NIFTY50_cleaned.csv")
yahoo = read("data/market/nifty.csv")

shared = own.index.intersection(yahoo.index)
difference = (own.loc[shared, 'close'] / yahoo.loc[shared, 'close'] - 1).abs().max()
print(f"NIFTY closes compared on {len(shared)} shared days, largest difference {difference:.4%}")
if difference > 0.001:
    sys.exit("The two NIFTY sources disagree. Check the data before going on.")

nifty = pd.concat([
    yahoo[yahoo.index < own.index[0]],
    own,
    yahoo[yahoo.index > own.index[-1]],
])[['open', 'high', 'low', 'close']]

# -------------------------------------------------
# 2. OTHER MARKETS
# -------------------------------------------------
markets = {name: read(f"data/market/{name}.csv") for name in MARKETS}

# -------------------------------------------------
# 3. NEXT SESSION (the row that script 27 forecasts)
# -------------------------------------------------
today = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).normalize()
next_session = max(today, nifty.index[-1] + pd.Timedelta(days=1))
while next_session.dayofweek >= 5:
    next_session += pd.Timedelta(days=1)

# -------------------------------------------------
# 4. SAVE
# -------------------------------------------------
data = build_dataset(nifty, markets, next_session)
data.to_csv("data/morning/morning_dataset.csv")

# Plain moves behind the next forecast, for the dashboard
overnight_moves(markets, nifty.index[-1], next_session).to_csv("data/morning/overnight_moves.csv")

print(f"Rows : {len(data) - 1} past sessions, {data.index[0].date()} to {data.index[-2].date()}")
print(f"Next : {next_session.date()} (no result yet)")
