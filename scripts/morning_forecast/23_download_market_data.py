# Downloads daily prices for NIFTY and for the markets that move while India is closed.
# Source: Yahoo Finance chart data. It is free and needs no account or key.
# Run it again at any time to bring every file up to date.

import json
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

OUT_DIR = Path("data/market")
START = "2007-01-01"

# file name: Yahoo symbol
MARKETS = {
    # India
    "nifty": "^NSEI",
    "banknifty": "^NSEBANK",
    "india_vix": "^INDIAVIX",
    # United States: trades after India has closed
    "sp500": "^GSPC",
    "nasdaq": "^IXIC",
    "us_vix": "^VIX",
    "emerging_etf": "EEM",
    "icici_us": "IBN",       # Indian companies listed in New York
    "hdfc_us": "HDB",
    "infosys_us": "INFY",
    # Asia: opens before India does
    "nikkei": "^N225",
    "kospi": "^KS11",
    "hangseng": "^HSI",
}
ASIA = {"nikkei", "kospi", "hangseng"}


# -------------------------------------------------
# 1. ONE MARKET
# -------------------------------------------------
def last_day_unfinished(last_bar, session, now):
    """True while the market is still trading, so its last row is not a real close yet."""
    return last_bar >= session["start"] and now < session["end"]


def download(name):
    start = int(pd.Timestamp(START).timestamp())
    url = (
        "https://query1.finance.yahoo.com/v8/finance/chart/"
        + urllib.parse.quote(MARKETS[name])
        + f"?period1={start}&period2={int(time.time())}&interval=1d"
    )
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})

    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=20) as response:
                result = json.load(response)["chart"]["result"][0]
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))

    # Dates are taken in the market's own time zone
    times = pd.to_datetime(result["timestamp"], unit="s", utc=True)
    times = times.tz_convert(result["meta"]["exchangeTimezoneName"])
    df = pd.DataFrame(result["indicators"]["quote"][0])[["open", "high", "low", "close", "volume"]]
    df.insert(0, "date", times.strftime("%Y-%m-%d"))

    # Asia keeps its unfinished day, because the forecast needs this morning's opening price
    session = result["meta"]["currentTradingPeriod"]["regular"]
    if name not in ASIA and last_day_unfinished(result["timestamp"][-1], session, time.time()):
        df = df.iloc[:-1]

    return df.dropna(subset=["open", "close"]).drop_duplicates("date", keep="last")


# -------------------------------------------------
# 2. ALL MARKETS
# -------------------------------------------------
def download_and_save(name):
    try:
        df = download(name)
    except Exception as error:
        return False, f"{name:13} FAILED, old file kept ({type(error).__name__}: {error})"
    df.to_csv(OUT_DIR / f"{name}.csv", index=False)
    return True, f"{name:13} {len(df):5} days, {df['date'].iloc[0]} to {df['date'].iloc[-1]}"


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(download_and_save, MARKETS))
    for _, message in results:
        print(message)
    if not all(ok for ok, _ in results):
        sys.exit("\nSome downloads failed. Run this script again before going on.")
    print(f"\nSaved to {OUT_DIR.as_posix()}/")
