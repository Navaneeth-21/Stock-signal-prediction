"""Shared by the backtests in scripts 22 and 26."""
import numpy as np


def run_backtest(position, next_return, cost):
    """Daily returns of a strategy.

    position[t] is decided at time t and earns next_return[t], the return that comes AFTER t.
    cost is the price of a full buy and sell, so each buy or each sell costs half of it.
    """
    traded = position.diff().abs().fillna(position.abs())
    return position * next_return - traded * cost / 2


def performance(daily_returns):
    """Summary of a return series with one row per trading day (zero when out of the market)."""
    equity = (1 + daily_returns).cumprod()
    peak = equity.cummax().clip(lower=1)
    return {
        'Total return': f"{equity.iloc[-1] - 1:+.1%}",
        'Sharpe': f"{np.sqrt(252) * daily_returns.mean() / daily_returns.std():.2f}",
        'Worst drop': f"{(equity / peak - 1).min():.1%}",
    }
