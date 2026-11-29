import tempfile
import unittest
from pathlib import Path

import pandas as pd

from market_analysis import PRICE, analyze, load_data


class AnalysisTests(unittest.TestCase):
    def test_known_returns_and_drawdown(self):
        data = pd.DataFrame(
            {PRICE: [100.0, 120.0, 90.0], "Volume": [10, 20, 30]},
            index=pd.date_range("2026-01-01", periods=3),
        )
        frame, metrics = analyze(data, "2026-01-01", "2026-01-03")
        self.assertAlmostEqual(metrics["performance"], -10)
        self.assertAlmostEqual(metrics["drawdown"], -25)
        self.assertAlmostEqual(metrics["change"], -25)
        self.assertTrue(pd.isna(frame["Return"].iloc[0]))

    def test_moving_average_has_prefilter_history(self):
        data = pd.DataFrame(
            {PRICE: range(1, 31), "Volume": 1},
            index=pd.date_range("2026-01-01", periods=30),
        )
        frame, _ = analyze(data, "2026-01-25", "2026-01-30")
        self.assertEqual(frame["MA20"].iloc[0], 15.5)

    def test_missing_price_and_invalid_volume(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.csv"
            path.write_text(
                f"DateTime;{PRICE};Volume\n2026-01-01;100;2\n2026-01-02;;3\n2026-01-03;90;-1\n"
            )
            data, report = load_data(path)
            self.assertEqual(len(data), 2)
            self.assertEqual(report["excluded"], 1)
            self.assertTrue(pd.isna(data["Volume"].iloc[-1]))

    def test_duplicate_dates_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "sample.csv"
            path.write_text(
                f"DateTime;{PRICE};Volume\n2026-01-01;100;2\n2026-01-01;90;3\n"
            )
            with self.assertRaises(ValueError):
                load_data(path)

    def test_naive_backtest_uses_only_previous_price(self):
        from market_analysis import naive_backtest

        data = pd.DataFrame(
            {PRICE: range(100, 110)}, index=pd.date_range("2026-01-01", periods=10)
        )
        result, scores = naive_backtest(data)
        self.assertEqual(len(result), 2)
        self.assertEqual(result["Prediction"].tolist(), [107, 108])
        self.assertEqual(scores, {"mae": 1.0, "rmse": 1.0})
        _, short_scores = naive_backtest(data.iloc[:9])
        self.assertEqual(short_scores, {})

    def test_ytd_uses_previous_year_and_respects_end_date(self):
        data = pd.DataFrame(
            {PRICE: [100.0, 110.0, 120.0, 150.0, 999.0], "Volume": 1},
            index=pd.to_datetime(
                ["2025-12-30", "2026-01-02", "2026-01-05", "2026-02-01", "2026-03-01"]
            ),
        )
        _, metrics = analyze(data, "2026-01-05", "2026-02-01")
        self.assertAlmostEqual(metrics["ytd"], 50.0)
        self.assertAlmostEqual(metrics["performance"], 25.0)
        self.assertEqual(metrics["ytd_reference"], pd.Timestamp("2025-12-30"))

    def test_missing_year_reference_and_short_history(self):
        import math

        data = pd.DataFrame(
            {PRICE: [100.0, 120.0, 90.0], "Volume": [1, 2, 3]},
            index=pd.date_range("2026-01-01", periods=3),
        )
        _, metrics = analyze(data, "2026-01-01", "2026-01-03")
        self.assertTrue(math.isnan(metrics["ytd"]))
        self.assertTrue(math.isnan(metrics["recent_volatility"]))
        self.assertTrue(math.isnan(metrics["volume_ratio"]))
        self.assertEqual(metrics["current_drawdown"], -25.0)
        self.assertEqual(metrics["days_since_peak"], 1)

    def test_recent_activity_uses_disjoint_windows_and_history(self):
        data = pd.DataFrame(
            {PRICE: range(100, 141), "Volume": [10] * 20 + [20] * 20 + [999]},
            index=pd.date_range("2026-01-01", periods=41),
        )
        _, metrics = analyze(data, "2026-02-07", "2026-02-09")
        self.assertEqual(metrics["volume_ratio"], 2.0)
        self.assertEqual(metrics["recent_volume_median"], 20.0)
        self.assertTrue(pd.notna(metrics["recent_volatility"]))

    def test_calendar_horizons_do_not_use_future_reference(self):
        from market_analysis import horizon_performance

        data = pd.DataFrame(
            {PRICE: [100.0, 130.0, 150.0]},
            index=pd.to_datetime(["2026-01-30", "2026-02-02", "2026-02-28"]),
        )
        result = horizon_performance(data)
        # Cible 28 janvier : la première observation est postérieure, donc inutilisable.
        self.assertTrue(pd.isna(result.loc["1 mois", "Performance"]))
        data.index = pd.to_datetime(["2026-01-28", "2026-02-02", "2026-02-28"])
        result = horizon_performance(data)
        self.assertEqual(result.loc["1 mois", "Reference"], pd.Timestamp("2026-01-28"))
        self.assertEqual(result.loc["1 mois", "Performance"], 50.0)
        self.assertTrue(pd.isna(result.loc["3 mois", "Performance"]))

    def test_stale_horizon_reference_is_unavailable(self):
        from market_analysis import horizon_performance

        data = pd.DataFrame(
            {PRICE: [100.0, 150.0]}, index=pd.to_datetime(["2026-01-01", "2026-02-28"])
        )
        self.assertTrue(pd.isna(horizon_performance(data).loc["1 mois", "Performance"]))

    def test_drawdown_recovery_and_ongoing_duration(self):
        from market_analysis import drawdown_episodes

        prices = pd.Series(
            [100.0, 90.0, 100.0, 100.0, 80.0, 95.0],
            index=pd.date_range("2026-01-01", periods=6),
        )
        episodes = drawdown_episodes(prices)
        self.assertEqual(episodes["Status"].tolist(), ["Récupéré", "En cours"])
        self.assertEqual(episodes["Days"].tolist(), [2, 2])
        self.assertEqual(episodes.iloc[1]["Peak"], pd.Timestamp("2026-01-04"))
        self.assertAlmostEqual(episodes.iloc[1]["Drawdown"], -20.0)
        data = pd.DataFrame({PRICE: prices, "Volume": 1})
        _, metrics = analyze(data, "2026-01-01", "2026-01-06")
        self.assertEqual(metrics["current_underwater_days"], 2)
        self.assertEqual(metrics["longest_underwater_days"], 2)

    def test_constant_prices_have_no_drawdown_or_range_position(self):
        data = pd.DataFrame(
            {PRICE: 100.0, "Volume": 1}, index=pd.date_range("2026-01-01", periods=25)
        )
        frame, metrics = analyze(data, "2026-01-01", "2026-01-25")
        self.assertTrue(metrics["episodes"].empty)
        self.assertEqual(metrics["current_underwater_days"], 0)
        self.assertEqual(metrics["longest_underwater_days"], 0)
        self.assertTrue(pd.isna(metrics["range_position"]))
        self.assertEqual(frame["Volatility20"].dropna().iloc[-1], 0.0)

    def test_extremes_and_rolling_volatility_no_future_leakage(self):
        data = pd.DataFrame(
            {PRICE: [100.0 + i for i in range(50)], "Volume": 1},
            index=pd.date_range("2026-01-01", periods=50),
        )
        original, metrics = analyze(data, "2026-01-20", "2026-02-05")
        changed = data.copy()
        changed.loc["2026-02-06":, PRICE] = 999999.0
        actual, new_metrics = analyze(changed, "2026-01-20", "2026-02-05")
        pd.testing.assert_series_equal(original["Volatility20"], actual["Volatility20"])
        pd.testing.assert_frame_equal(metrics["horizons"], new_metrics["horizons"])
        self.assertEqual(metrics["range_high"], new_metrics["range_high"])
        self.assertEqual(metrics["best_date"], pd.Timestamp("2026-01-21"))
        self.assertEqual(metrics["worst_date"], pd.Timestamp("2026-02-05"))
        # Les 20 premières variations sont requises, même si 20 cours existent.
        full, _ = analyze(data, "2026-01-01", "2026-02-05")
        self.assertTrue(pd.isna(full["Volatility20"].iloc[19]))
        self.assertTrue(pd.notna(full["Volatility20"].iloc[20]))

    def test_ytd_does_not_skip_missing_previous_year(self):
        data = pd.DataFrame(
            {PRICE: [100.0, 120.0, 130.0], "Volume": 1},
            index=pd.to_datetime(["2024-12-31", "2026-01-01", "2026-01-02"]),
        )
        _, metrics = analyze(data, "2026-01-01", "2026-01-02")
        self.assertTrue(pd.isna(metrics["ytd"]))
