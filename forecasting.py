# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Forecast one monthly series and optionally run rolling backtests."""
import numpy as np
import pandas as pd
from pandas.tseries.offsets import MonthEnd

from custom_svr import evaluate, forecast_all_horizons, make_backtest_plan, validate_history


def predict_at(history, horizon, loss, options):
    origin = history.monthly.iloc[-1]
    validate_history(history, horizon, options)
    result = forecast_all_horizons(history, origin, max_forecast_horizon=horizon,
                                   loss=loss, **options).sort_values("Horizon")
    expected = pd.date_range(origin + MonthEnd(1), periods=horizon, freq=MonthEnd())
    if (result.Horizon.tolist() != list(range(1, horizon + 1))
            or not expected.equals(pd.DatetimeIndex(result.monthly))
            or not np.isfinite(result.sales_prediction.to_numpy(float)).all()):
        raise ValueError("Invalid forecasts for the requested months.")
    return result.rename(columns={"monthly": "target_date", "sales_prediction": "prediction", "Horizon": "horizon"})


def backtest_calendar(frame, horizon, origins, first_target=None):
    if first_target is None:
        return make_backtest_plan(frame, horizon, origins, 1, None, True)
    first = pd.Period(first_target, freq="M").to_timestamp("M")
    last = frame.monthly.iloc[-1]
    if not frame.monthly.iloc[0] < first <= last:
        raise ValueError("Choose an observed first target month with earlier training data.")
    last_origin = first - MonthEnd(1) + MonthEnd(origins - 1)
    if last_origin > last:
        raise ValueError(f"For {origins} origins, training data must extend through {last_origin:%Y-%m}. "
                         f"Data ends in {last:%Y-%m}. Reduce the number of origins or add more observations.")
    rows = []
    for number in range(1, origins + 1):
        origin = first - MonthEnd(1) + MonthEnd(number - 1)
        for step in range(1, horizon + 1):
            rows.append((number, origin, step, origin + MonthEnd(step)))
    return pd.DataFrame(rows, columns=["forecast_no", "origin", "horizon", "target_date"])


def run_monthly(frame, horizon, origins, loss, options, progress=None, *, first_target=None):
    plan = None
    if origins:
        plan = backtest_calendar(frame, horizon, origins, first_target)
        validate_history(frame.loc[frame.monthly <= plan.origin.min()], horizon, options)
    if progress:
        progress(0, origins + 1, "Forecasting future sales")
    future = predict_at(frame, horizon, loss, options)
    if plan is None:
        return future, None
    rows = []
    # Require a full seasonal cycle at every origin for a fair comparison.
    seasonal = (frame.monthly <= plan.origin.min()).sum() >= 12
    for i, (origin, group) in enumerate(plan.groupby("origin", sort=True), start=1):
        if progress:
            progress(i, origins + 1,
                     f"Backtest {i}/{origins} · training through {origin:%Y-%m} · "
                     f"forecast {group.target_date.min():%Y-%m} – {group.target_date.max():%Y-%m}")
        history = frame.loc[frame.monthly <= origin]
        forecast = predict_at(history, horizon, loss, options)
        rows.append(group.merge(forecast, on=["target_date", "horizon"], validate="one_to_one")
                    .assign(model="Custom SVR"))
        rows.append(group.assign(model="Last observed value", prediction=history.sales.iloc[-1]))
        if seasonal:
            cycle = history.sales.iloc[-12:].to_numpy()
            rows.append(group.assign(model="Seasonal naive (12)", prediction=cycle[(group.horizon.to_numpy()-1) % 12]))
    predictions = pd.concat(rows, ignore_index=True)
    known = predictions.target_date <= frame.monthly.iloc[-1]
    detail, overall, by_origin, by_horizon = evaluate(predictions.loc[known], frame)
    if not known.all():
        pending = predictions.loc[~known].assign(actual=np.nan, error=np.nan, APE_pct=np.nan)
        detail = pd.concat([detail, pending], ignore_index=True).sort_values(["forecast_no", "model", "horizon"])
    return future, (detail, overall, by_origin, by_horizon)
