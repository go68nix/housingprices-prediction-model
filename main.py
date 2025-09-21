import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score

path = 'housing-prediction/database.csv' 
df = pd.read_csv(path, decimal=',', parse_dates=['observation_date']).sort_values('observation_date')
num_cols = [
    'Real Residential Property Prices for Germany (% per year)',
    'Inflation',
    'Hourly Earnings: Earnings',
    'Interest Rates'
]
for c in num_cols:
    df[c] = df[c].astype(str).str.replace(',', '.', regex=False)  # unify to dot-decimal
    df[c] = pd.to_numeric(df[c], errors='coerce')

df['year'] = df['observation_date'].dt.year
df['earnings_yoy_pct'] = df['Hourly Earnings: Earnings'].pct_change(fill_method=None) * 100

y_col = 'Real Residential Property Prices for Germany (% per year)' #the one to predict

# Lag features testing
df['rpp_lag1'] = df[y_col].shift(1)
df['inflation_lag1'] = df['Inflation'].shift(1)
df['earnings_yoy_lag1'] = df['earnings_yoy_pct'].shift(1)
df['rate_lag1'] = df['Interest Rates'].shift(1)

# apparently useful to flag post-2021 regime change
df['post_2021'] = (df['year'] >= 2022).astype(int)

# see formula
X_cols = ['rpp_lag1', 'inflation_lag1', 'earnings_yoy_lag1', 'rate_lag1', 'post_2021']

data = df.dropna(subset=X_cols + [y_col]).copy()
cutoff_year = (input("give the year to train up to (example 2012) "))
while not cutoff_year.isdigit() or int(cutoff_year) not in data['year'].values:
    print('Invalid year, try again')
    cutoff_year = (input("give the year to train up to (example 2012) "))
cutoff_year = int(cutoff_year)

train = data[data['year'] <= cutoff_year]
test = data[data['year'] > cutoff_year]
X_train, y_train = train[X_cols], train[y_col]
X_test, y_test = test[X_cols], test[y_col]
pipe = Pipeline(steps=[
    ('prep', ColumnTransformer([
        ('num', Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler', StandardScaler()),
        ]), X_cols)
    ])),
    ('model', Ridge(alpha=1.0))
])
pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)
print(f'Baseline — RMSE={rmse:.3f}, R2={r2:.3f}, train_n={len(train)}, test_n={len(test)}')

# Naive baseline (carry-forward last year's actual) and sign accuracy
naive_pred = test[y_col].shift(1).fillna(train[y_col].iloc[-1])
naive_rmse = mean_squared_error(y_test, naive_pred) ** 0.5
try:
    naive_r2 = r2_score(y_test, naive_pred)
except Exception:
    naive_r2 = float('nan')
sign_acc = (np.sign(y_pred) == np.sign(y_test)).mean()
print(f'Naive — RMSE={naive_rmse:.3f}, R2={naive_r2:.3f}')
print(f'Sign accuracy (model): {sign_acc:.2%}')

# Sanity-check a chosen year (must be after cutoff)
while True:
    x = (input("give the year to test after cutoff year "))
    if x== "exit":
        break
    while  not x.isdigit() or int(x )<= cutoff_year or int(x) not in data['year'].values:
        print('Invalid year, try again')
        x = (input("give the year to test after cutoff year "))
    x = int(x)
    row_2014 = data.loc[data['year'] == x, X_cols]
    if len(row_2014):
        actual_2014 = float(data.loc[data['year'] == x, y_col])
        pred_2014 = float(pipe.predict(row_2014)[0])
        print(' actual vs predicted:', actual_2014, '->', pred_2014)