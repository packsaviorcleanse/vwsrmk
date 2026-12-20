# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Run: python -m streamlit run app.py"""
import hashlib
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from monthly_data import monthly_series, read_table
from custom_svr import ALL_LOSSES, CONSTRAINT, GENERAL_FORECAST_OPTIONS, LOSS, STABILITY_TYPES
from forecasting import backtest_calendar, run_monthly


def default_column(columns, candidates, fallback):
    for index, name in enumerate(columns):
        if name.casefold() in candidates:
            return index
    return fallback


def forecast_chart(series, future):
    actual = series.rename(columns={"monthly": "Month", "sales": "Sales"})
    projected = future.rename(columns={"target_date": "Month", "prediction": "Sales"})
    line = pd.concat([actual.assign(Series="Actual"),
                      pd.concat([actual.tail(1), projected[["Month", "Sales"]]]).assign(Series="Forecast")])
    return alt.Chart(line).mark_line(point=True, strokeWidth=2).encode(
        x=alt.X("Month:T", title=None, axis=alt.Axis(format="%Y-%m", labelOverlap=True)),
        y=alt.Y("Sales:Q", title=None, scale=alt.Scale(zero=False)),
        color=alt.Color("Series:N", scale=alt.Scale(domain=["Actual", "Forecast"],
                        range=["#176858", "#bf570e"]), legend=alt.Legend(title=None, orient="top")),
        strokeDash=alt.StrokeDash("Series:N", scale=alt.Scale(domain=["Actual", "Forecast"],
                                  range=[[1, 0], [5, 3]]), legend=None),
        tooltip=[alt.Tooltip("Month:T", format="%Y-%m"), "Series:N", alt.Tooltip("Sales:Q", format=",.3f")],
    ).properties(height=320)


def download(table, label, filename):
    st.download_button(label, table.to_csv(index=False).encode("utf-8-sig"),
                       file_name=filename, mime="text/csv")


st.set_page_config(page_title="Monthly Sales Forecasting with Custom SVR", layout="wide")
st.title("Monthly Sales Forecasting with Custom SVR")
source = st.radio("Data source", ["Perrin Frères sample", "Upload a file"], horizontal=True)
separator, decimal, date_format = None, ".", ""
if source == "Upload a file":
    file = st.file_uploader("Monthly data", type=["csv", "xlsx", "parquet"],
                            help="Use one row per month for a single series. Excel imports use the first sheet.")
    if file is None:
        st.stop()
    name, content = file.name, file.getvalue()
    with st.expander("File settings"):
        if name.lower().endswith(".csv"):
            separators = {"Automatic": None, "Comma": ",", "Semicolon": ";",
                          "Tab": "\t", "Pipe": "|"}
            separator = separators[st.selectbox("CSV delimiter", list(separators))]
        decimal = st.selectbox("Decimal separator", [".", ","])
        date_format = st.text_input("Date format (optional)", placeholder="%Y-%m or%d.%m.%Y",
                                    help="Automatic parsing treats 03/04/2024 as 3 April.")
else:
    name = "perrin_freres.csv"
    content = Path(__file__).with_name(name).read_bytes()

try:
    raw = read_table(content, name, separator)
    raw.columns = raw.columns.map(str)
    cols = list(raw.columns)
    if len(cols) < 2 or not raw.columns.is_unique:
        raise ValueError("Provide at least two distinct column names. Check the delimiter.")
except Exception as exc:
    st.error(f"Unable to read the file. {exc}")
    st.stop()

left, right = st.columns(2)
date_col = left.selectbox("Month column", cols, index=default_column(
    cols, {"monthly", "month", "date", "ds"}, 0))
targets = [c for c in cols if c != date_col]
target_col = right.selectbox("Sales column", targets, index=default_column(
    targets, {"sales", "y", "demand", "target"}, 0))
try:
    series = monthly_series(raw, date_col, target_col, date_format.strip(), decimal)
except (ValueError, TypeError, OverflowError) as exc:
    st.error(str(exc))
    st.stop()

st.caption(f"{name} · {len(series)} months · {series.monthly.iloc[0]:%Y-%m} – {series.monthly.iloc[-1]:%Y-%m}")
with st.expander("Preview data"):
    st.dataframe(series.rename(columns={"monthly": date_col, "sales": target_col}), hide_index=True)

st.subheader("Model settings")
left, right = st.columns(2)
horizon = left.number_input("Forecast horizon (months)", min_value=1, value=1,
                            help="A six-month horizon fits six separate models from T+1 to T+6.")
lag = right.number_input("Number of lags", min_value=1, value=12,
                         help="With 12 lags, the T+6 model uses values from 6 to 17 months before the target month.")
with st.expander("Loss, constraints and Optuna"):
    left, right = st.columns(2)
    loss = left.selectbox("Loss function", ALL_LOSSES, index=ALL_LOSSES.index(LOSS))
    constraint = right.selectbox("Coefficient constraint", STABILITY_TYPES, index=STABILITY_TYPES.index(CONSTRAINT))
    trials = left.number_input("Optuna trials per horizon and origin", min_value=0, value=0,
                               help="Set to zero for fixed parameters. Try a small budget before running 50 trials.")
    folds = right.number_input("Inner validation origins", min_value=1, value=12,
                               disabled=trials == 0,
                               help="Evaluate each trial at this many historical origins within the training period.")
    metric = left.selectbox("Tuning metric", ["MAPE", "MAE"], disabled=trials == 0,
                            help="Choose MAE if inner validation includes zero sales.")
    mode = right.selectbox("Inner validation method", ["original_prefix", "horizon_only", "original_prefix_mean_std"],
                           disabled=trials == 0)
    if trials:
        st.caption(f"Optuna runs {trials} trials for each origin and horizon. "
                   f"Each trial uses {folds} inner validation origins.")
    else:
        st.caption("Optuna is off. The model uses fixed parameters and skips inner validation.")
origins = 0
first_target = None
if st.checkbox("Run a rolling backtest"):
    origins = st.number_input("Number of backtest origins", min_value=1, value=12,
                              help="Each origin advances by one month.")
    months = series.monthly.iloc[1:].dt.strftime("%Y-%m").tolist()
    complete = "Automatic · latest complete windows"
    backward = "Count back from the last observed month"
    selection = st.selectbox("First forecast month (T+1)", [complete, backward, *months],
                             help="Counting back sets the final T+1 target to the last observed month. "
                                  "Alternatively, choose a specific starting month.")
    if selection == backward:
        if origins >= len(series):
            st.error("Insufficient history. Reduce the number of backtest origins.")
            st.stop()
        first_target = series.monthly.iloc[-origins].strftime("%Y-%m")
    elif selection != complete:
        first_target = selection
    try:
        calendar = backtest_calendar(series, horizon, origins, first_target)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    observed = calendar.target_date <= series.monthly.iloc[-1]
    observed_h = int((observed & calendar.horizon.eq(horizon)).sum())
    preview = calendar.assign(known=observed).groupby("forecast_no", as_index=False).agg(
        origin=("origin", "first"), start=("target_date", "min"), end=("target_date", "max"), known=("known", "sum"))
    for col in ["origin", "start", "end"]:
        preview[col] = preview[col].dt.strftime("%Y-%m")
    preview.columns = ["Test", "Training through", "First target (T+1)", f"Last target (T+{horizon})", "Observed months"]
    st.caption(f"First target {calendar.target_date.min():%Y-%m} · last target {calendar.target_date.max():%Y-%m}. "
               f"{int(observed.sum())} of {len(calendar)} forecasts can be scored. "
               f"At T+{horizon}, {observed_h} of {origins} forecasts have actuals.")
    if not observed.all():
        st.info("The forecast includes months without observations. "
                "Actuals and errors will be blank for those months.")
    with st.expander("Show backtest calendar"):
        st.dataframe(preview, hide_index=True)

options = dict(GENERAL_FORECAST_OPTIONS, max_lag_k=lag, n_trials=trials, validation_origins=folds,
               constraint_type=constraint, tuning_metric=metric, validation_mode=mode)
digest = hashlib.sha256(pd.util.hash_pandas_object(series, index=False).values.tobytes()).hexdigest()
signature = (name, date_col, target_col, digest, horizon, origins, first_target, loss, tuple(options.items()))
if st.button("Run forecast", type="primary"):
    st.session_state.pop("svr_result", None)
    bar = st.progress(0, text="Running forecast…")
    try:
        future, report = run_monthly(series, horizon, origins, loss, options,
                                     lambda i, n, text: bar.progress(i / n, text=text),
                                     first_target=first_target)
        st.session_state["svr_result"] = (signature, future, report)
    except Exception as exc:
        st.error(f"Forecast failed. {exc}")
    finally:
        bar.empty()

saved = st.session_state.get("svr_result")
if saved is not None and saved[0] == signature:
    _, future, report = saved
    st.subheader(f"{target_col} · future forecast")
    st.altair_chart(forecast_chart(series, future), width="stretch")
    result = future[["target_date", "horizon", "prediction"]].copy()
    result["target_date"] = result.target_date.dt.strftime("%Y-%m")
    result.columns = ["monthly", "horizon", "sales_forecast"]
    st.dataframe(result, hide_index=True)
    download(result, "Download forecast", "monthly_forecast.csv")
    if report is not None:
        detail, overall, by_origin, by_horizon = report
        st.subheader("Backtest performance")
        st.caption("WAPE and bias are percentages. Positive bias indicates overforecasting overall.")
        for tab, table in zip(st.tabs(["Overall", "By horizon", "By origin"]),
                              [overall, by_horizon, by_origin]):
            tab.dataframe(table.round(3), hide_index=True)
        if "Seasonal naive (12)" not in overall.model.values:
            st.caption("The first origin has fewer than 12 months of history, so the seasonal benchmark is unavailable.")
        download(detail, "Download backtest predictions and actuals", "monthly_backtest.csv")
