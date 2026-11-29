"""Régressions de l'interface, dont un serveur conservant les anciens calculs."""

import importlib.util
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

import market_analysis

ROOT = Path(__file__).resolve().parents[1]


class DashboardTests(unittest.TestCase):
    def start(self):
        app = AppTest.from_file(str(ROOT / "brvm_dashboard.py")).run(timeout=60)
        self.assertEqual(len(app.exception), 0, list(app.exception))
        return app

    def test_running_server_with_previous_analysis_module(self):
        # L'ancienne version ne retourne aucune clé ytd : reproduit le serveur
        # resté ouvert pendant la refonte, plutôt qu'un lancement à froid.
        spec = importlib.util.spec_from_file_location(
            "previous_analysis", ROOT / "version/v1_2026-10-22/market_analysis.py"
        )
        previous = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(previous)
        with patch.object(market_analysis, "analyze", previous.analyze):
            app = self.start()
            ytd = next(
                metric for metric in app.metric if metric.label == "Depuis janvier"
            )
            self.assertNotEqual(ytd.value, "—")
            self.assertEqual(len(app.tabs), 4)

    def test_theme_and_moving_averages(self):
        app = self.start()
        app.button[0].click().run()
        self.assertFalse(app.session_state.light_theme)
        for toggle in app.sidebar.toggle:
            toggle.set_value(not toggle.value)
        app.run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.tabs[0].get("plotly_chart")), 5)

    def test_date_boundaries_and_missing_references(self):
        app = self.start()
        cases = [
            (date(2025, 10, 21), date(2025, 10, 22), False),
            (date(2025, 10, 25), date(2025, 10, 26), True),
            (date(2025, 10, 21), date(2025, 10, 21), True),
            (date(2026, 10, 20), date(2025, 10, 21), True),
            (date(2026, 10, 1), date(2026, 10, 20), False),
        ]
        for start, end, warning in cases:
            with self.subTest(start=start, end=end):
                app.sidebar.date_input[0].set_value(start)
                app.sidebar.date_input[1].set_value(end)
                app.run()
                self.assertEqual(len(app.exception), 0)
                self.assertEqual(bool(app.warning), warning)
                if start == date(2025, 10, 21) and not warning:
                    ytd = next(
                        metric
                        for metric in app.metric
                        if metric.label == "Depuis janvier"
                    )
                    self.assertEqual(ytd.value, "—")

    def test_enriched_kpis_and_reference_tables(self):
        app = self.start()
        labels = {metric.label for metric in app.metric}
        self.assertTrue(
            {
                "Baisse en cours",
                "Plus longue baisse",
                "Meilleure variation",
                "Pire variation",
                "Position dans l’intervalle récent",
            }.issubset(labels)
        )
        self.assertEqual(len(app.tabs[0].get("plotly_chart")), 5)
        self.assertGreaterEqual(len(app.tabs[1].dataframe), 3)

    def test_machine_learning_click_and_stale_parameters(self):
        app = self.start()
        self.assertEqual(app.tabs[3].label, "Machine learning")
        self.assertNotIn("ml_result", app.session_state)
        app.checkbox(key="ml_chronos").set_value(False).run()
        with patch(
            "brvm_forecasting.visualization.dashboard.save_experiment",
            return_value=ROOT / "artifacts/forecasting/test",
        ):
            app.button(key="ml_train").click().run(timeout=60)
        self.assertEqual(len(app.exception), 0, list(app.exception))
        self.assertIn("ml_result", app.session_state)
        result = app.session_state["ml_result"]
        self.assertEqual(result["metadata"]["splits"]["test"]["count"], 50)
        self.assertEqual(len(result["predictions"]["test"]), 50)
        self.assertIn("CatBoost", result["predictions"]["test"].columns)
        self.assertEqual(result["metadata"]["config"]["depth"], 4)
        self.assertEqual(len(app.tabs[3].get("plotly_chart")), 6)
        app.slider(key="ml_lags").set_value(12).run(timeout=60)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.tabs[3].get("plotly_chart")), 1)
        self.assertTrue(
            any("anciens résultats" in message.value for message in app.tabs[3].info)
        )

    def test_legacy_metadata_error_keeps_training_results_visible(self):
        from importlib.metadata import PackageNotFoundError

        app = self.start()
        app.checkbox(key="ml_chronos").set_value(False).run()
        with patch(
            "brvm_forecasting.visualization.dashboard.save_experiment",
            side_effect=PackageNotFoundError("scikit-learn"),
        ):
            app.button(key="ml_train").click().run(timeout=60)
        self.assertEqual(len(app.exception), 0)
        self.assertIn("ml_result", app.session_state)
        self.assertEqual(len(app.tabs[3].get("plotly_chart")), 6)
        self.assertTrue(
            any("export local impossible" in item.value for item in app.warning)
        )
