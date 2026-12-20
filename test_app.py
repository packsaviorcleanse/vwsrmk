# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
import unittest
from pathlib import Path
from io import BytesIO
import pandas as pd
from streamlit.testing.v1 import AppTest
from monthly_data import read_table, monthly_series
from custom_svr import LOSS, GENERAL_FORECAST_OPTIONS
from forecasting import run_monthly

ROOT = Path(__file__).parent

class MonthlyForecastTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.read_csv(ROOT / "perrin_freres.csv")
        self.series = monthly_series(self.data, "monthly", "sales", "", ".")

    def test_formats(self):
        for fmt in ["xlsx", "parquet", "csv"]:
            buf = BytesIO()
            getattr(self.data, "to_excel" if fmt == "xlsx" else "to_" + fmt)(buf, index=False)
            table = read_table(buf.getvalue(), "sales." + fmt)
            pd.testing.assert_frame_equal(monthly_series(table, "monthly", "sales", "", "."), self.series)

    def test_invalid_months(self):
        for frame in (self.data.drop(index=2), pd.concat([self.data, self.data.head(1)],ignore_index=True)):
            with self.assertRaises(ValueError):
                monthly_series(frame, "monthly", "sales", "", ".")

    def test_rolling(self):
        options = dict(GENERAL_FORECAST_OPTIONS, n_trials=0)
        future, report = run_monthly(self.series, 3, 2, LOSS, options)
        self.assertEqual(future.horizon.tolist(), [1,2,3])
        self.assertEqual(len(report[0]),18)
        self.assertTrue(report[0].actual.notna().all())

    def test_ui(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
        self.assertEqual([s.value for s in app.selectbox[:2]], ["monthly", "sales"])
        app.checkbox[0].check().run()
        app.button[0].click().run()
        self.assertFalse(app.exception or app.error, str(app.exception)+str(app.error))
        self.assertEqual(len(app.get("download_button")),2)
        self.assertEqual(list(app.dataframe[2].value.columns), ["monthly","horizon","sales_forecast"])
