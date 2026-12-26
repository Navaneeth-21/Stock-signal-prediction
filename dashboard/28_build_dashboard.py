# Puts the results that the other scripts saved into one page: results/dashboard.html
# run_dashboard.py runs this as its last step. The page itself is designed in template.html.

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

NEW_FROM = "2024-01-01"   # the morning forecast was designed on the years before this

# saved forecasts: (script, name on the page, what it does)
MODELS = {
    "05_momentum_rule": ("05", "Momentum rule", "Tomorrow goes the same way as today"),
    "05_trend_rule": ("05", "Trend rule", "Up while the 5-day average is above the 10-day average"),
    "06_logistic_regression": ("06", "Logistic regression", "Learns from the last few days of prices"),
    "07_random_forest": ("07", "Random forest", "Learns from the last few days of prices"),
    "08_big_moves": ("08", "Big moves only", "Momentum rule, only after moves of more than 0.5%"),
    "09_big_moves_uptrend": ("09", "Big moves in an uptrend", "Momentum rule, only after big moves above the 10-day average"),
    "10_big_moves_uptrend_calm": ("10", "Signal days, momentum rule", "Signal days are big moves in a calm uptrend"),
    "14_signal_logistic_regression": ("14", "Signal days, logistic regression", "Learns from the signal days only"),
    "15_signal_random_forest": ("15", "Signal days, random forest", "Learns from the signal days only"),
}


def read(path, **options):
    if not Path(path).exists():
        sys.exit(f"{path} is missing. Run: python run_dashboard.py --all")
    return pd.read_csv(path, **options)


def score(forecast, actual):
    """How often up/down forecasts were right, next to always guessing "up" on the same days."""
    right = forecast == actual
    difference = right.astype(float) - actual
    return {
        'days': len(actual),
        'right': right.mean(),
        'always_up': actual.mean(),
        'difference': difference.mean(),
        'margin': 1.96 * difference.std() / np.sqrt(len(difference)),
    }


# -------------------------------------------------
# 1. THE NEXT SESSION
# -------------------------------------------------
if not Path("results/27_next_forecast.json").exists():
    sys.exit("results/27_next_forecast.json is missing. Run: python run_dashboard.py")
page = {
    'updated': f"{datetime.now():%Y-%m-%d %H:%M}",
    'next': json.loads(Path("results/27_next_forecast.json").read_text()),
    'moves': read("data/morning/overnight_moves.csv", index_col='market')['move'].to_dict(),
}

# -------------------------------------------------
# 2. HOW OFTEN THE MORNING FORECAST WAS RIGHT
# -------------------------------------------------
dated = {'parse_dates': ['date'], 'index_col': 'date'}
past = read("results/25_morning_forecast.csv", **dated)
past['up'] = past['up'].astype(int)
past['forecast'] = (past['Average of both'] > 0.5).astype(int)
past['sure'] = (past['Average of both'] - 0.5).abs() + 0.5
past['nifty'] = read("data/morning/morning_dataset.csv", **dated)['full_day_return']
new, built = past[past.index >= NEW_FROM], past[past.index < NEW_FROM]

page['recent'] = [
    {'date': f"{date:%Y-%m-%d}", 'up': row['forecast'], 'sure': row['sure'],
     'nifty': row['nifty'], 'right': bool(row['forecast'] == row['up'])}
    for date, row in past.tail(60).iloc[::-1].iterrows()
]
page['new'] = score(new['forecast'], new['up'])
page['built'] = score(built['forecast'], built['up'])
page['very_sure'] = score(new['forecast'][new['sure'] >= 0.7], new['up'][new['sure'] >= 0.7])
page['years'] = [
    {'year': year, 'new': bool(part.index[0] >= pd.Timestamp(NEW_FROM)), **score(part['forecast'], part['up'])}
    for year, part in past.groupby(past.index.year)
]
page['certainty'] = []
for low, high in [(0.50, 0.55), (0.55, 0.60), (0.60, 0.65), (0.65, 0.70), (0.70, 1.01)]:
    group = {'label': f"{low:.0%} or more" if high > 1 else f"{low:.0%} to {high:.0%}"}
    for name, period in {'new': new, 'built': built}.items():
        part = period[(period['sure'] >= low) & (period['sure'] < high)]
        group[name] = score(part['forecast'], part['up'])
    page['certainty'].append(group)

# -------------------------------------------------
# 3. TRADING IT
# -------------------------------------------------
moves = read("results/26_move_before_and_after_open.csv").set_index('Period')
results = read("results/26_trading_results.csv", dtype=str)
growth = read("results/26_growth_of_100.csv", parse_dates=['date'])
STRATEGIES = ['Buy and hold the index', 'Step aside on weak days', 'Day trade']

page['trading'] = {}
for (period, cost), part in growth.groupby(['Period', 'Cost']):
    # About 600 points are plenty for a line. Counting back from the end keeps the last day.
    points = part.iloc[::-max(1, len(part) // 600)].iloc[::-1]
    start = part['date'].iloc[0] - pd.Timedelta(days=1)
    rows = results[(results['Period'] == period) & (results['Cost'].astype(float) == cost)].set_index('Strategy')
    page['trading'].setdefault(period, {
        'days': moves.loc[period, 'Days'],
        'before_open': moves.loc[period, 'Before the open'],
        'after_open': moves.loc[period, 'After the open'],
        'costs': {},
    })['costs'][f"{cost:.2%}"] = {
        'dates': [f"{date:%Y-%m-%d}" for date in [start, *points['date']]],
        'lines': {name: [100, *points[name].round(1)] for name in STRATEGIES},
        'table': [{'strategy': name, 'end': part[name].iloc[-1], 'drop': rows.loc[name, 'Worst drop'],
                   'trades': rows.loc[name, 'Trades']} for name in STRATEGIES],
    }

# -------------------------------------------------
# 4. ALL MODELS ON THE SAME YEARS
# -------------------------------------------------
last_day = "2025-12-31"   # the earlier models stop here
same_years = past.loc[NEW_FROM:last_day]
page['models'] = [{
    'script': "25", 'name': "Morning forecast", 'about': "Uses the overnight moves, at 09:00 the next morning",
    'morning': True, **score(same_years['forecast'], same_years['up'])
}]
for file, (script, name, about) in MODELS.items():
    saved = read(f"results/{file}.csv", **dated).loc[NEW_FROM:last_day]
    page['models'].append({
        'script': script, 'name': name, 'about': about,
        'morning': False, **score(saved['forecast'], saved['actual'])
    })
page['models'].sort(key=lambda model: -model['difference'])

ideas = read("results/22_signal_backtest.csv", dtype=str)
page['signal_trading'] = [
    {'idea': row['Idea'].lstrip('0123456789 '), 'script': row['Idea'][:2] if row['Idea'][0].isdigit() else "",
     'result': row['Total return'], 'drop': row['Worst drop'], 'trades': row['Trades']}
    for _, row in ideas.iterrows()
]

# -------------------------------------------------
# 5. WRITE THE PAGE
# -------------------------------------------------
template = Path("dashboard/template.html").read_text(encoding="utf-8")
data = json.dumps(page, default=float, allow_nan=False).replace("</", "<\\/")
Path("results/dashboard.html").write_text(template.replace("__DATA__", data), encoding="utf-8")
print("Saved results/dashboard.html")
