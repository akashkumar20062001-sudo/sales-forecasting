# 📈 Retail Sales Forecasting

Forecasting daily store sales six months ahead to support inventory and staffing decisions.

## Problem
Over-stocking ties up cash, and under-stocking loses sales. This project forecasts daily sales and checks the model against naive baselines, which is the standard any forecast has to beat.

## Dataset
Four years (2021–2024) of synthetic daily sales (`src/generate_data.py`) containing:
- an upward **trend**
- **weekly** seasonality (weekend peaks) and **yearly** seasonality
- **holiday** effects (Black Friday week, Christmas run-up, Christmas Day closure)
- random **promotions** (+25%) and temperature

## Approach
1. **EDA**: trend with a 30-day rolling mean, day-of-week and monthly patterns
2. **Feature engineering**: calendar features, holiday flags, **lag features (7, 14, 28, 364 days)** and rolling statistics. Every lag is at least 7 days, so the model never sees future data.
3. **Time-based split**: train on Jan 2021–Jun 2024 and test on **Jul–Dec 2024** (no random shuffling)
4. **Models**:
   - Seasonal naive: last week's value
   - Seasonal naive: last year's value, scaled for growth
   - **HistGradientBoostingRegressor** on a log target

## Results (6-month hold-out)

| Model | MAE | MAPE |
|---|---|---|
| Naive (last week) | 223.9 | 17.1% |
| Naive (last year) | 172.1 | 12.7% |
| **Gradient Boosting** | **163.9** | **12.3%** |

Gradient Boosting cuts error by **27% compared with the weekly naive baseline**. At monthly level, which is what most planning uses, forecast totals are within **±7%** of actual sales every month (`outputs/monthly_forecast.csv`).

![EDA](outputs/eda.png)
![Forecast](outputs/forecast.png)

## Run it
```bash
pip install -r requirements.txt
python src/main.py
```

## Possible extensions
Prophet/SARIMA comparison · walk-forward cross-validation · prediction intervals (quantile loss) · multi-store hierarchical forecasting

## Skills demonstrated
Time-series analysis · Lag/rolling features · Leakage-safe validation · Baseline benchmarking · Gradient boosting
