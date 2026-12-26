"""Updates the forecast and opens the dashboard in your browser.

    python run_dashboard.py          latest prices, next forecast, dashboard
    python run_dashboard.py --all    also runs the earlier scripts again, after you change one of them

The first run always includes the earlier scripts, because their results don't exist yet.
"""
import os
import subprocess
import sys
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PAGE = ROOT / "results/dashboard.html"

EARLIER_SCRIPTS = ["01", "02", "04", "05", "06", "07", "08", "09", "10", "11", "12", "13", "14", "15", "22"]
DAILY_STEPS = {
    "23": "Downloading the latest prices",
    "24": "Preparing the morning data",
    "25": "Testing the forecast on every year since 2012",
    "26": "Testing what trading it would have earned",
    "27": "Forecasting the next session",
    "28": "Building the dashboard",
}


def run(number, message):
    print(f"{message} ...", flush=True)
    script = [*ROOT.glob(f"scripts/**/{number}_*.py"), *ROOT.glob(f"dashboard/{number}_*.py")][0]
    result = subprocess.run(
        [sys.executable, str(script)], cwd=ROOT, env={**os.environ, "PYTHONUTF8": "1"},
        capture_output=True, text=True, encoding="utf-8",
    )
    if result.returncode != 0:
        print(result.stdout + result.stderr, flush=True)
        sys.exit(f"{script.name} stopped with the message above, so the dashboard was not updated.")
    return result.stdout


if __name__ == "__main__":
    if "--all" in sys.argv or not (ROOT / "results/22_signal_backtest.csv").exists():
        for number in EARLIER_SCRIPTS:
            run(number, f"Running script {number}")

    printed = {number: run(number, message) for number, message in DAILY_STEPS.items()}

    print(printed["27"])
    print(f"Dashboard: {PAGE}")
    webbrowser.open(PAGE.as_uri())
