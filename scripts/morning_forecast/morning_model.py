"""Features and models for the 09:00 forecast. Used by scripts 24, 25 and 27.

Each row is one NIFTY session and asks: will it close above the previous close?
A row may only use what was already known at 09:00 India time that morning:

- India (NIFTY, Bank Nifty, India VIX): up to the previous session's close.
- United States: sessions dated before today. They are over by 03:00 India time.
- Japan, Korea and Hong Kong: only today's OPENING price. They open between 05:30 and 07:00 India time.

Anything later would be looking into the future, and the accuracy would be fake.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FIRST_DAY = "2008-03-10"   # India VIX starts in March 2008

# How far each market moved, divided by how far it usually moves
MOVES = [
    'sp500_change', 'sp500_session', 'nasdaq_session', 'emerging_session', 'us_vix_change',
    'icici_us_session', 'hdfc_us_session', 'infosys_us_session',
    'nikkei_open', 'kospi_open', 'hangseng_open',
    'nifty_return_1d', 'nifty_return_5d', 'nifty_gap', 'nifty_intraday', 'nifty_vs_ma20',
    'banknifty_vs_nifty', 'india_vix_change',
]
FEATURES = MOVES + ['nifty_volatility_20', 'india_vix_level']

# What happened afterwards. Never use these as features.
OUTCOMES = ['up', 'full_day_return', 'overnight_gap', 'open_to_close']


def last_known(series, dates, include_same_day):
    """The latest value of a market before each date (or on that date, if include_same_day)."""
    series = series.dropna()
    side = "right" if include_same_day else "left"
    position = series.index.searchsorted(dates, side=side) - 1
    return np.where(position >= 0, series.to_numpy()[np.maximum(position, 0)], np.nan)


def build_dataset(nifty, markets, next_session=None):
    """One row per NIFTY session. next_session adds a last row that has features but no outcome yet."""
    close = nifty['close']

    # ---- India, as it stood at each close ----
    india = pd.DataFrame(index=nifty.index)
    india['nifty_return_1d'] = close.pct_change()
    india['nifty_return_5d'] = close.pct_change(5)
    india['nifty_gap'] = nifty['open'] / close.shift(1) - 1
    india['nifty_intraday'] = close / nifty['open'] - 1
    india['nifty_vs_ma20'] = close / close.rolling(20).mean() - 1
    india['nifty_volatility_20'] = india['nifty_return_1d'].rolling(20).std()
    bank = pd.Series(last_known(markets['banknifty']['close'], india.index, True), india.index)
    india['banknifty_vs_nifty'] = bank.pct_change() - india['nifty_return_1d']
    india['india_vix_level'] = last_known(markets['india_vix']['close'], india.index, True)
    india['india_vix_change'] = india['india_vix_level'].pct_change()

    # ---- Each session only sees India as of the previous close ----
    sessions = nifty.index
    if next_session is not None:
        sessions = sessions.append(pd.DatetimeIndex([next_session]))
    today, previous = sessions[1:], sessions[:-1]
    data = pd.DataFrame(india.loc[previous].to_numpy(), index=today, columns=india.columns)

    # ---- United States: everything since India's previous close ----
    for name in ('sp500', 'nasdaq', 'emerging', 'icici_us', 'hdfc_us', 'infosys_us'):
        market = markets['emerging_etf' if name == 'emerging' else name]
        open_to_close = np.log(market['close'] / market['open']).cumsum()
        data[f'{name}_session'] = last_known(open_to_close, today, False) - last_known(open_to_close, previous, False)
    for name in ('sp500', 'us_vix'):
        price = markets[name]['close']
        data[f'{name}_change'] = last_known(price, today, False) / last_known(price, previous, False) - 1

    # ---- Asia: this morning's opening price against its last close before India closed ----
    for name in ('nikkei', 'kospi', 'hangseng'):
        market = markets[name]
        opening = market['open'].reindex(today).to_numpy()
        latest = np.where(np.isnan(opening), last_known(market['close'], today, False), opening)
        data[f'{name}_open'] = latest / last_known(market['close'], previous, True) - 1

    # ---- Divide each move by its usual size over the past 250 sessions (past only) ----
    usual_size = data[MOVES].rolling(250, min_periods=40).std().shift(1)
    data[MOVES] = (data[MOVES] / usual_size).clip(-4, 4).fillna(0)

    # ---- Outcomes ----
    data['full_day_return'] = close.pct_change().reindex(today)
    data['overnight_gap'] = (nifty['open'] / close.shift(1) - 1).reindex(today)
    data['open_to_close'] = (close / nifty['open'] - 1).reindex(today)
    data['up'] = (data['full_day_return'] > 0).astype(float).where(data['full_day_return'].notna())

    return data.loc[FIRST_DAY:, FEATURES + OUTCOMES].rename_axis('date')


def overnight_moves(markets, previous, session):
    """How far each foreign market has moved since India's previous close, for the dashboard.

    A market that hasn't traded since then is left out.
    """
    moves = {}
    for name in ('sp500', 'nasdaq', 'icici_us', 'hdfc_us', 'infosys_us'):
        close = markets[name]['close']
        since = close[(close.index >= previous) & (close.index < session)]   # New York trades after India has closed
        if len(since):
            moves[name] = since.iloc[-1] / close[close.index < previous].iloc[-1] - 1

    for name in ('nikkei', 'kospi', 'hangseng'):
        close, opening = markets[name]['close'], markets[name]['open']
        latest = close[(close.index > previous) & (close.index < session)].iloc[-1:]
        if session in opening.index:
            latest = opening[[session]]
        if len(latest):
            moves[name] = latest.iloc[0] / close[close.index <= previous].iloc[-1] - 1

    return pd.Series(moves, name='move', dtype=float).rename_axis('market')


def make_models():
    return {
        'Logistic regression': make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.01, max_iter=1000)
        ),
        'Random forest': RandomForestClassifier(
            n_estimators=300,
            max_depth=6,
            min_samples_leaf=25,
            max_features=0.33,
            n_jobs=-1,
            random_state=42
        ),
    }


def train_and_forecast(train, test):
    """Chance of an up day for each row of test: one column per model, plus their average."""
    chance = pd.DataFrame(index=test.index)
    for name, model in make_models().items():
        model.fit(train[FEATURES], train['up'])
        chance[name] = model.predict_proba(test[FEATURES])[:, 1]
    chance['Average of both'] = chance.mean(axis=1)
    return chance
