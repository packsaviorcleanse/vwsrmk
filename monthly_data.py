# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Read one regularly spaced monthly series."""
import csv
from io import BytesIO, StringIO
from pathlib import Path

import numpy as np
import pandas as pd


def read_table(content, name, separator=None):
    suffix = Path(name).suffix.lower()
    if suffix == ".xlsx":
        return pd.read_excel(BytesIO(content), engine="openpyxl")
    if suffix == ".parquet":
        return pd.read_parquet(BytesIO(content))
    if suffix != ".csv":
        raise ValueError("Choose a CSV, XLSX or Parquet file.")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("cp1254")
    if separator is None:
        header = next((line for line in text.splitlines() if line.strip()), "")
        try:
            separator = csv.Sniffer().sniff(header, delimiters=",;\t|").delimiter
        except csv.Error:
            raise ValueError("Select the CSV delimiter in File settings.") from None
    return pd.read_csv(StringIO(text), sep=separator, dtype=str)


def monthly_series(raw, date_col, target_col, date_format, decimal):
    if date_col == target_col:
        raise ValueError("Choose different columns for dates and sales.")
    selected = raw[[date_col, target_col]].dropna(how="all")
    if selected.empty:
        raise ValueError("No observations found in the selected columns.")
    date_values = selected[date_col]
    text = date_values.astype("string").str.strip()
    if pd.api.types.is_datetime64_any_dtype(date_values):
        dates = pd.to_datetime(date_values, errors="coerce")
    elif date_format:
        dates = pd.to_datetime(text, format=date_format, errors="coerce")
    elif text.str.fullmatch(r"\d{6}").fillna(False).all():
        dates = pd.to_datetime(text, format="%Y%m", errors="coerce")
    else:
        # Use day-first parsing only when the year is not first.
        year_first = text.str.match(r"^\d{4}[-/]").fillna(False)
        dates = pd.to_datetime(text.where(year_first), format="mixed", errors="coerce")
        dates = dates.fillna(pd.to_datetime(text.where(~year_first), format="mixed",
                                           dayfirst=True, errors="coerce"))
    values = selected[target_col]
    if not pd.api.types.is_numeric_dtype(values):
        values = values.astype("string").str.strip()
        if decimal == ",":
            values = values.str.replace(",", ".", regex=False)
    values = pd.to_numeric(values, errors="coerce").astype(float)
    bad = dates.isna() | ~np.isfinite(values)
    if bad.any():
        sample = selected.loc[bad].iloc[0]
        raise ValueError(f"Cannot parse {sample[date_col]!s} / "
                         f"{sample[target_col]!s}. Check the date format and decimal separator.")
    frame = pd.DataFrame({"monthly": dates.dt.to_period("M").dt.to_timestamp("M"), "sales": values})
    frame = frame.sort_values("monthly").reset_index(drop=True)
    repeated = frame.monthly.duplicated()
    if repeated.any():
        month = frame.loc[repeated, "monthly"].iloc[0]
        raise ValueError(f"Multiple rows for {month:%Y-%m}. Provide one observation per month.")
    calendar = pd.date_range(frame.monthly.iloc[0], frame.monthly.iloc[-1], freq=pd.offsets.MonthEnd())
    missing = calendar.difference(frame.monthly)
    if not missing.empty:
        raise ValueError("Missing months: " + ", ".join(missing[:10].strftime("%Y-%m")))
    return frame
