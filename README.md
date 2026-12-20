> 📈 **free trading signals — daily picks** — [subscribe here](https://194-242-56-10.sslip.io/m/gh)

# Monthly Sales Forecasting with Custom SVR

See how a support vector regression (SVR) model performs against simple seasonal forecasts. This Streamlit app fits a separate model for each forecast horizon, compares predictions with observed sales and exports the results as CSV files.

**21 loss functions · 6 coefficient constraint settings · Rolling backtests · Optional Optuna tuning**

## Run locally

Use Python 3.12 and run the commands from the folder containing `app.py`. No API key is required.

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

### macOS and Linux

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open the local URL printed in the terminal. Press Ctrl+C to stop the server. On subsequent runs, only the last command is needed. The bundled configuration binds the server to the local machine.

## Try the sample

1. Select **Perrin Frères sample**. The included [monthly sales series](perrin_freres.csv) covers 105 months from January 1964 through September 1972.
2. Keep the horizon at 1 month and the lag count at 12. Leave Optuna trials at 0.
3. Select **Run a rolling backtest**. Choose 12 origins and the latest complete windows.
4. Click **Run forecast**. Compare the scores under **Backtest performance** and download the forecast or the detailed predictions.

### Example backtest

The table reports one-month-ahead forecasts for October 1971 through September 1972. Each model uses only observations available through its forecast origin. The SVR uses the default asymmetric relative epsilon loss and volatility-adaptive L1 cap.

| Model | MAE | RMSE | WAPE | MAPE | Bias |
|---|---:|---:|---:|---:|---:|
| Custom SVR | 309.03 | 453.06 | 5.43% | **6.79%** | −0.46% |
| Last observed value | 2,189.67 | 3,135.48 | 38.47% | 52.21% | +0.11% |
| Seasonal naive (12) | **306.33** | **345.10** | **5.38%** | 7.00% | −1.13% |

Custom SVR achieved the lowest MAPE in this window. Repeating the previous year's sales produced the lowest MAE, RMSE and WAPE. These 12 forecasts illustrate why the choice of metric matters. Evaluate additional periods before selecting a model for a new series.

## Use your own data

Choose **Upload a file** and select a CSV, Excel workbook (first sheet) or Parquet file. Map the date and target fields using the two dropdowns. The app standardizes them internally to `monthly` and `sales`.

```csv
monthly,sales
2024-01,2815
2024-02,2672
2024-03,2755
```

This excerpt shows the format. Supply a longer history for training. With 12 lags, a one-month horizon and tuning disabled, the first fit requires at least 13 months. Backtesting and inner validation require additional history.

- Provide one numeric observation per calendar month for a single series. Resolve duplicates and missing months before fitting.
- Dates are sorted and aligned to month end. Use `YYYY-MM` or specify a date format in **File settings**. Ambiguous dates such as 03/04/2024 default to 3 April.
- Choose the CSV delimiter and decimal separator if automatic parsing does not match the file. Other columns are ignored.
- Keep private data outside the repository. The app reads uploads on the machine running Streamlit.

## How the model works
At origin T, the model for horizon h predicts sales at T+h. With 12 lags, it uses the observations from T through T−11. This corresponds to lags h through h+11 relative to the target. Later horizons do not depend on earlier model predictions.

The model standardizes sales within each training window. The default loss allows a relative tolerance and assigns different costs to underprediction and overprediction. The default constraint adjusts the L1 coefficient bound using historical volatility. The implementation uses CVXPY for convex optimization and supports SciPy for selected smooth objectives.

### Tuning and evaluation

- **Optuna** runs separately for each horizon and origin. Start with a few trials. Training time grows with the number of origins, horizons, trials and inner validation windows.
- **Inner validation** scores the last horizon alone (`horizon_only`), averages errors over horizons 1 through h (`original_prefix`), or adds a standard deviation penalty (`original_prefix_mean_std`). Choose MAE if validation contains zero sales.
- **Rolling backtests** advance by one month. The seasonal benchmark repeats the last 12 observations when every origin has a full year of history. Incomplete windows retain future predictions with blank actuals and errors. Scores use observed targets only.
- **Metrics** use prediction minus actual as the error. WAPE divides total absolute error by total absolute sales. Bias uses the same denominator with signed errors. Positive bias indicates overforecasting. Both percentages are undefined when the denominator is zero. MAPE excludes zero actuals and reports the remaining count in `MAPE_n`.

## Outputs and source files

| File | Purpose |
|---|---|
| `monthly_forecast.csv` | Download with monthly, horizon and sales_forecast |
| `monthly_backtest.csv` | Download with forecast origins, target dates, predictions, actuals and errors |
| [app.py](app.py) | Streamlit controls, charts and downloads |
| [monthly_data.py](monthly_data.py) | File parsing, column mapping and monthly validation |
| [forecasting.py](forecasting.py) | Forecasts, backtest calendar and benchmarks |
| [custom_svr.py](custom_svr.py) | Features, losses, constraints, solvers, tuning and metrics |
| [test_app.py](test_app.py) | Input, forecasting and Streamlit tests |

Run `python -m unittest -v` in the activated environment, or use `.\.venv\Scripts\python.exe -m unittest -v` on Windows.


---

### 📡 Signals & updates

- **free trading signals — daily picks** → https://194-242-56-10.sslip.io/m/gh
- Daily picks, fresh setups. [Open →](https://194-242-56-10.sslip.io/m/gh)
