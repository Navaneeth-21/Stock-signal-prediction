# Forecast for the next NIFTY session.
# It is at its best between 08:00 and 09:00 India time on a trading day.
# run_dashboard.py, in the project folder, downloads the latest prices and then runs this.

import json
from pathlib import Path

import pandas as pd

from morning_model import train_and_forecast

# -------------------------------------------------
# 1. TRAIN ON THE YEARS BEFORE THIS ONE, FORECAST THE LAST ROW
# -------------------------------------------------
# Script 25 tests the forecast in exactly this way, so its accuracy applies here too
data = pd.read_csv("data/morning/morning_dataset.csv", parse_dates=['date'], index_col='date')
session = data.iloc[[-1]]
date = session.index[0]
previous = data.index[-2]
history = data[data.index.year < date.year]

chance_up = train_and_forecast(history, session)['Average of both'].iloc[0]
direction = "UP" if chance_up > 0.5 else "DOWN"
certainty = max(chance_up, 1 - chance_up)

print(f"\nFORECAST FOR {date:%A %d %B %Y}")
print("-" * 40)
print(f"Previous close was on : {previous:%A %d %B %Y}")
print(f"Chance of closing up  : {chance_up:.0%}")
print(f"Forecast              : {direction}, {certainty:.0%} sure")

# -------------------------------------------------
# 2. HOW GOOD WERE FORECASTS LIKE THIS ONE?
# -------------------------------------------------
past = pd.read_csv("results/25_morning_forecast.csv", parse_dates=['date'], index_col='date')
past_chance = past['Average of both']
similar = ((past_chance - 0.5).abs() + 0.5 - certainty).abs() <= 0.03
right = ((past_chance > 0.5) == (past['up'] == 1))[similar]

# -------------------------------------------------
# 3. IS THIS MORNING'S INFORMATION IN YET?
# -------------------------------------------------
missing = [
    country for name, country in {"nikkei": "Japan", "kospi": "Korea", "hangseng": "Hong Kong"}.items()
    if pd.read_csv(f"data/market/{name}.csv", parse_dates=['date'])['date'].iloc[-1] < date
]
now = pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)
early = now < date + pd.Timedelta(hours=8)

if early:
    print("\nEARLY FORECAST: this morning's information isn't in yet, so it is less reliable.")
    print("Run python run_dashboard.py again between 08:00 and 09:00 India time on the day.")
else:
    print(f"Past forecasts this sure were right {right.mean():.0%} of the time ({len(right)} days)")
    if missing:
        print(f"\nNOTE: no opening price today for {', '.join(missing)}, probably because of a holiday there.")

# -------------------------------------------------
# 4. SAVE FOR THE DASHBOARD
# -------------------------------------------------
Path("results/27_next_forecast.json").write_text(json.dumps({
    'session': f"{date:%Y-%m-%d}",
    'previous_session': f"{previous:%Y-%m-%d}",
    'chance_up': chance_up,
    'similar_days': len(right),
    'similar_right': right.mean(),
    'early': early,
    'missing': missing,
}, indent=2))
