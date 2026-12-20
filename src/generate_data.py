"""Generate a synthetic daily retail sales series with trend, seasonality, holidays and promotions."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "daily_sales.csv"


def generate(start: str = "2021-01-01", end: str = "2024-12-31", seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    n = len(dates)
    t = np.arange(n)

    trend = 1000 + 0.35 * t
    weekly = np.array([0.9, 0.85, 0.88, 0.95, 1.1, 1.3, 1.2])[dates.dayofweek]
    yearly = 1 + 0.15 * np.sin(2 * np.pi * (dates.dayofyear - 80) / 365.25)
    holiday = np.ones(n)
    holiday[(dates.month == 11) & (dates.day >= 24) & (dates.day <= 30)] = 1.6   # Black Friday week
    holiday[(dates.month == 12) & (dates.day >= 10) & (dates.day <= 24)] = 1.45  # Christmas run-up
    holiday[(dates.month == 12) & (dates.day == 25)] = 0.2
    promo = (rng.random(n) < 0.08).astype(int)
    temperature = 15 + 12 * np.sin(2 * np.pi * (dates.dayofyear - 110) / 365.25) + rng.normal(0, 3, n)

    sales = trend * weekly * yearly * holiday * (1 + 0.25 * promo) * rng.lognormal(0, 0.06, n)
    return pd.DataFrame({
        "date": dates, "sales": sales.round(2), "promotion": promo,
        "temperature_c": temperature.round(1),
    })


if __name__ == "__main__":
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    generate().to_csv(DATA_PATH, index=False)
    print(f"Saved {DATA_PATH}")
