# Walk-forward test of the 09:00 forecast.
# For each year, the models learn only from the years before it and then forecast that year,
# so every forecast below was made without seeing its own future.

import numpy as np
import pandas as pd

from morning_model import train_and_forecast

FIRST_YEAR = 2012
PERIODS = {
    "2012-2023 (used to choose features and models)": (2012, 2023),
    "2024-2025 (the project's test years)": (2024, 2025),
    "2026 on   (newer than the project's own data)": (2026, 9999),
}

# -------------------------------------------------
# 1. WALK FORWARD
# -------------------------------------------------
data = pd.read_csv("data/morning/morning_dataset.csv", parse_dates=['date'], index_col='date')
data = data.dropna(subset=['up'])   # the next session has no result yet
year = data.index.year

forecasts = pd.concat([
    train_and_forecast(data[year < y], data[year == y])
    for y in range(FIRST_YEAR, year.max() + 1)
])
MODELS = list(forecasts.columns)
forecasts['up'] = data['up']
forecasts.to_csv("results/25_morning_forecast.csv")

# -------------------------------------------------
# 2. ACCURACY
# -------------------------------------------------
right = pd.DataFrame({m: (forecasts[m] > 0.5) == (forecasts['up'] == 1) for m in MODELS})
year = forecasts.index.year

rows, sure_rows = {}, {}
for name, (first, last) in PERIODS.items():
    part = (year >= first) & (year <= last)
    if not part.any():
        continue
    rows[name] = {'Days': part.sum(), "Always 'up'": f"{forecasts['up'][part].mean():.1%}"}
    rows[name].update({m: f"{right[m][part].mean():.1%}" for m in MODELS})
    rows[name]['Margin of error'] = f"+/-{1.96 * np.sqrt(0.25 / part.sum()):.1%}"

    # The average's own certainty: a 65% chance of up, or of down, counts as 65% sure
    certainty = (forecasts['Average of both'][part] - 0.5).abs() + 0.5
    hits = right['Average of both'][part]
    sure_rows[name] = {}
    for level in (0.60, 0.70):
        sure = certainty >= level
        sure_rows[name][f"{level:.0%}+ sure: share of days"] = f"{sure.mean():.0%}"
        sure_rows[name][f"{level:.0%}+ sure: right"] = f"{hits[sure].mean():.1%}"

print("\n09:00 FORECAST: WILL NIFTY CLOSE ABOVE ITS PREVIOUS CLOSE?")
print("---------------------------------------------------------")
print(pd.DataFrame(rows).T.to_string())

print("\nWhen the average of both is more certain")
print(pd.DataFrame(sure_rows).T.to_string())

print("\nYear by year")
print(pd.DataFrame({
    "Always 'up'": forecasts['up'].groupby(year).mean().map("{:.1%}".format),
    'Average of both': right['Average of both'].groupby(year).mean().map("{:.1%}".format),
}).to_string())
