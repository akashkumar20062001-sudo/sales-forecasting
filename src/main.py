"""Daily sales forecasting: decomposition, baselines and a gradient-boosted model on lag features."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error

from generate_data import DATA_PATH, generate

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs"
HORIZON_START = "2024-07-01"  # hold out the final 6 months


def load_data() -> pd.DataFrame:
    if not DATA_PATH.exists():
        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        generate().to_csv(DATA_PATH, index=False)
    return pd.read_csv(DATA_PATH, parse_dates=["date"]).set_index("date")


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["dayofweek"] = df.index.dayofweek
    df["month"] = df.index.month
    df["dayofyear"] = df.index.dayofyear
    df["weekofyear"] = df.index.isocalendar().week.astype(int)
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)
    df["is_black_friday_week"] = ((df["month"] == 11) & df.index.day.isin(range(24, 31))).astype(int)
    df["is_xmas_runup"] = ((df["month"] == 12) & df.index.day.isin(range(10, 25))).astype(int)
    df["is_xmas_day"] = ((df["month"] == 12) & (df.index.day == 25)).astype(int)
    df["t"] = np.arange(len(df))
    # Lags >= 7 days so the model can forecast a week ahead without leakage
    for lag in [7, 14, 28, 364]:
        df[f"lag_{lag}"] = df["sales"].shift(lag)
    df["rolling_mean_28"] = df["sales"].shift(7).rolling(28).mean()
    df["rolling_std_28"] = df["sales"].shift(7).rolling(28).std()
    return df


def main() -> None:
    OUT.mkdir(exist_ok=True)
    df = load_data()
    print(f"Loaded {len(df):,} days ({df.index.min().date()} -> {df.index.max().date()})")

    fig, axes = plt.subplots(3, 1, figsize=(14, 10))
    df["sales"].plot(ax=axes[0], lw=0.6)
    df["sales"].rolling(30).mean().plot(ax=axes[0], color="red", label="30-day avg")
    axes[0].set(title="Daily sales", ylabel="Sales")
    axes[0].legend()
    df.groupby(df.index.dayofweek)["sales"].mean().plot.bar(ax=axes[1], color="#4C72B0", rot=0)
    axes[1].set(title="Average sales by day of week (0 = Mon)")
    df.groupby(df.index.month)["sales"].mean().plot.bar(ax=axes[2], color="#55A868", rot=0)
    axes[2].set(title="Average sales by month")
    fig.tight_layout()
    fig.savefig(OUT / "eda.png", dpi=120)
    plt.close(fig)

    feat = add_features(df).dropna()
    train, test = feat[feat.index < HORIZON_START], feat[feat.index >= HORIZON_START]
    X_cols = [c for c in feat.columns if c != "sales"]

    preds = {
        "Seasonal naive (last week)": test["lag_7"],
        "Seasonal naive (last year)": test["lag_364"] * (train["sales"][-365:].mean() / train["sales"][-730:-365].mean()),
    }
    model = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, max_leaf_nodes=31, random_state=42)
    model.fit(train[X_cols], np.log(train["sales"]))
    preds["Gradient Boosting"] = pd.Series(np.exp(model.predict(test[X_cols])), index=test.index)

    results = {
        name: {"MAE": round(mean_absolute_error(test["sales"], p), 1),
               "MAPE_%": round(100 * mean_absolute_percentage_error(test["sales"], p), 2)}
        for name, p in preds.items()
    }
    for name, r in results.items():
        print(f"{name:28s} {r}")

    fig, ax = plt.subplots(figsize=(14, 5))
    train["sales"][-120:].plot(ax=ax, color="gray", label="Train (last 120 days)")
    test["sales"].plot(ax=ax, color="black", lw=1, label="Actual")
    preds["Gradient Boosting"].plot(ax=ax, color="#C44E52", lw=1, label="Gradient Boosting forecast")
    preds["Seasonal naive (last week)"].plot(ax=ax, color="#4C72B0", lw=0.8, alpha=0.6, label="Naive (last week)")
    ax.axvline(pd.Timestamp(HORIZON_START), ls="--", color="k", alpha=0.5)
    ax.set(title="Hold-out forecast: Jul-Dec 2024", ylabel="Sales")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "forecast.png", dpi=120)
    plt.close(fig)

    monthly = pd.DataFrame({"actual": test["sales"], "forecast": preds["Gradient Boosting"]}).resample("ME").sum()
    monthly["error_%"] = (monthly["forecast"] / monthly["actual"] - 1) * 100
    print(f"\nMonthly totals (Gradient Boosting):\n{monthly.round(1)}")
    monthly.round(2).to_csv(OUT / "monthly_forecast.csv")
    (OUT / "metrics.json").write_text(json.dumps(results, indent=2))
    print(f"\nOutputs saved to {OUT}")


if __name__ == "__main__":
    main()
