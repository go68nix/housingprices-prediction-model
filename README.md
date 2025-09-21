## Housing Prediction (Germany) — Annual Linear Regression

This project forecasts annual Real Residential Property Prices for Germany (percentage change per year) using a simple, transparent linear modeling pipeline built with pandas and scikit‑learn.

The workflow loads a curated macro dataset, engineers a few intuitive features, and fits a linear regression to explain or forecast price growth. It supports a time‑aware train/test split (by cutoff year) and reports basic metrics (RMSE, R²) plus an on‑demand year prediction.

(this is still a first draft and test results arent satisfying enough due to database that can be improved)
---

## Dataset

Source file: `database.csv`

Columns:
- `Real Residential Property Prices for Germany (% per year)`: target variable (X)
- `observation_date`: annual timestamps 
- `Inflation`: consumer inflation (annual %)
- `Hourly Earnings: Earnings`: earnings index (level)
- `Interest Rates`: short rate indicator 

Data prep highlights:
- European comma decimals are normalized to dot decimals for numeric parsing.
- Earnings YoY is derived as `earnings_yoy_pct = pct_change(earnings_index) * 100`.
- Rows with missing required inputs/target are dropped for the chosen modeling setup.
- Interest rates for the later years were filled/curated to ensure complete coverage for 2017+ (you can replace with your preferred series, e.g., mortgage rates or 10Y yields).

---

## Feature Engineering (current script)

Baseline features used by the starter model in `main.py`:
- `Inflation` (same‑year level)
- `earnings_yoy_pct` (year‑over‑year change of the earnings index)
- `Interest Rates` (same‑year level)

Notes:
- This “contemporaneous” setup is useful for explanatory analysis; for true forecasting (predicting next year), you’ll typically want to use lagged features (e.g., `rate_lag1`, `inflation_lag1`, `rpp_lag1`) to avoid look‑ahead bias and better capture timing.

Optional feature ideas (easy to add):
- Lags: `*_lag1`, `*_lag2` of target and drivers for 1‑step‑ahead forecasts
- Changes: `rate_change = diff(Interest Rates)`, `inflation_change = diff(Inflation)`
- Real rate: `Interest Rates - Inflation`
- Regime flag: `post_2021 = 1{year >= 2022}` to capture the rate‑hike era

---

## Modeling Approach

The code uses a scikit‑learn `Pipeline`:
- `SimpleImputer(strategy='median')` — guards against small gaps in features
- `StandardScaler()` — normalizes features to stabilize optimization
- `LinearRegression()` — ordinary least squares baseline

Why linear regression?
- It’s interpretable and quick to iterate.
- Coefficient signs/magnitudes can be compared to economic intuition.

When to consider Ridge/ElasticNet:
- If inflation and interest rates are collinear (common post‑2022), use `Ridge(alpha=…)` to stabilize coefficients and reduce overfitting.
- For automatic feature shrinking/selection, try `ElasticNet`.

Time‑aware validation:
- The script splits by a user‑entered cutoff year (train ≤ cutoff, test > cutoff). This avoids shuffling across time.
- For stronger validation, you can replace the single split with `TimeSeriesSplit` cross‑validation.

---

## How to Run

1) Install dependencies:
```bash
python3 -m pip install pandas scikit-learn numpy
```

2) Run the script:
```bash
python3 "housing-prediction/main.py"
```

3) When prompted:
- Enter a training cutoff year (e.g., `2021`). All years ≤ cutoff are used for training; later years are used for test.
- Enter a year after the cutoff to print its actual vs predicted value.
- enter exit to finish testing

Outputs printed:
- RMSE and R² on the hold‑out years
- Actual vs predicted for the year you requested

Tip: you can try with your own database by making sure the structure is the same as this one and by modifiyng the path in main.py
---

## Project Structure

```
housing-prediction/
	├─ main.py                       # training/evaluation script
	├─ README.md                     # this document
	└─ database.csv                  # dataset (annual)
```

---

## Metrics and Benchmarks

- RMSE: Root Mean Squared Error over test years
- R²: Coefficient of determination over test years (can be unstable on 2–3 year test windows)
- Baseline to compare against (recommended):
	- Naive carry‑forward: predict this year as last year’s actual
	- Simple average or median of train

---

## Limitations

- Regime shifts: 2022–2024 are atypical (inflation spike, rate hikes). A plain linear model on same‑year levels may miss that; use lags and a `post_2021` flag, or evaluate pre/post regimes separately.
- Feature proxies: Policy rate ≠ mortgage rate. If available, mortgage rates or 10Y yields may align better with housing finance costs.
- Small sample: Annual data has few points; prefer parsimonious models and regularization.
- Forecast realism: If you don’t know next year’s inflation/rates, use lagged features for 1‑step‑ahead forecasts instead of same‑year levels.

---

## Next Steps (Suggestions)
- improve results for special case years such as 2009 and 2020
- improve the database by adding more factors and correcting potential missing years
- Switch model step to `Ridge(alpha=1.0)` and add lagged drivers/target for a true forecast.
- engineer `real_rate`, `rate_change`, `inflation_change`, and `post_2021` to capture regime effects.
- Use `TimeSeriesSplit` to tune regularization (e.g., via `GridSearchCV`).
- export evaluation tables (actual vs predicted) to CSV for quick plotting.
- Consider modeling ΔRPP (year‑over‑year change) instead of level if signs are often wrong.

---
