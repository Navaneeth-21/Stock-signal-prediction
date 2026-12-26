# NIFTY 50 direction forecast

Forecasts, at 09:00 India time, whether the NIFTY 50 will close above or below its previous close, and shows the results on a dashboard.

![The dashboard on 26 December 2026](dashboard/example.png)

## Use it

```
pip install -r requirements.txt
python run_dashboard.py
```

This downloads the latest prices, makes the next forecast and opens the dashboard in your browser. It takes about a minute.

Run it between 08:00 and 09:00 India time on a trading day. Any earlier and the Asian opening prices are missing, which makes the forecast less reliable; the dashboard tells you when that is the case. It doesn't know India's market holidays.

## How accurate it is

| Period | Trading days | Always guess "up" | Forecast |
|---|---|---|---|
| 2012–2023, used to build the model | 2,957 | 54.2% | 65.9% |
| 2024–2025, not used to build it | 498 | 52.6% | 59.8% |
| 2026 up to 24 December, not used to build it | 241 | 50.2% | 66.0% |

**It doesn't make a trading profit.** The forecast works because US and Asian markets move while India is closed, and NIFTY's opening price already includes most of that move. Since 2024, trading at the open on the days it was at least 60% sure lost money even before costs.

## Folders

```
run_dashboard.py       updates everything and opens the dashboard
dashboard/             the page, and script 28 that fills it with the results
data/raw/              the original NIFTY 50 prices, 2015 to 2025
scripts/
  prepare_data/        01-02      clean the prices and split them by date
  daily_models/        03-07      forecast the next day from today's close
  signal_models/       08-15      the same, only on signal days: big moves in a calm uptrend
  morning_forecast/    23-25, 27  download prices, build the data, test the forecast, make the next one
  backtests/           22, 26     what trading the signal days and the morning forecast would have earned
    old/               16-21      first backtests, replaced by 22
```

The scripts fill `data/processed`, `data/signals`, `data/market`, `data/morning` and `results`. Those files are not on GitHub, because `run_dashboard.py` creates them again. Prices come from Yahoo Finance, whose data is for personal use, not for republishing.

Don't rely on the results of scripts 16-21: they credit each signal with the return that came before it.

## Changing something

- Run single scripts from the project folder, for example `python scripts/signal_models/11_build_signal_dataset.py`.
- After changing one of the scripts 01-15 or 22, run `python run_dashboard.py --all`. Without `--all` it only updates the morning forecast.
- A feature may only use what was known at 09:00 that morning. The rules are at the top of `morning_model.py`.
- Compare every accuracy with always guessing "up" on the same days.
- The 2024-2026 results have now been seen. If you change the model, make your choices on 2012-2023 and judge them on days after 24 December 2026.
