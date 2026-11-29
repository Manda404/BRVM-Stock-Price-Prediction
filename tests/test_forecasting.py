"""Isolation temporelle, vrais ajustements et reproductibilité des exports."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import pandas as pd

from brvm_forecasting.config.settings import BASELINE, MODELS, ForecastConfig
from brvm_forecasting.data.splitting import chronological_split
from brvm_forecasting.evaluation.metrics import scores
from brvm_forecasting.features.lags import lagged_training
from brvm_forecasting.models import fit_forecast
from brvm_forecasting.tracking.artifacts import save_experiment
from brvm_forecasting.training.experiment import run_experiment


def sample(n=120):
    rng = np.random.default_rng(42)
    return pd.Series(
        100 * np.exp(np.cumsum(rng.normal(0.001, 0.01, n))),
        index=pd.bdate_range("2025-01-01", periods=n),
        name="Cours",
    )


class ForecastingTests(TestCase):
    def test_split_is_contiguous_and_disjoint(self):
        y = sample()
        train, validation, test = chronological_split(y, ForecastConfig())
        pd.testing.assert_series_equal(pd.concat([train, validation, test]), y)
        self.assertLess(train.index[-1], validation.index[0])
        self.assertLess(validation.index[-1], test.index[0])
        self.assertEqual([len(x) for x in (train, validation, test)], [72, 24, 24])
        with self.assertRaises(ValueError):
            chronological_split(y.iloc[:20], ForecastConfig())
        with self.assertRaises(ValueError):
            chronological_split(y.iloc[::-1], ForecastConfig())

    def test_lagged_features_exclude_target(self):
        changes = np.arange(1, 10) / 100
        prices = np.exp(np.r_[0.0, changes.cumsum()])
        x, y = lagged_training(prices, 3)
        np.testing.assert_allclose(x[0], changes[:3][::-1])
        self.assertAlmostEqual(y[0], changes[3])

    def test_known_error_metrics(self):
        result = scores([10.0, 20.0], [12.0, 18.0], [1.0, 3.0, 5.0])
        self.assertEqual(result["MAE"], 2.0)
        self.assertEqual(result["RMSE"], 2.0)
        self.assertEqual(result["MASE"], 1.0)
        self.assertEqual(result["Biais"], 0.0)

    def test_all_four_estimators_fit_and_predict(self):
        config = ForecastConfig(iterations=10, use_chronos=False)
        for name in config.model_names:
            with self.subTest(model=name):
                predicted, _ = fit_forecast(name, sample(100).to_numpy(), 5, config)
                self.assertEqual(predicted.shape, (5,))
                self.assertTrue(np.isfinite(predicted).all())
                self.assertTrue((predicted > 0).all())

    def test_test_targets_do_not_change_test_predictions_or_selection(self):
        config = ForecastConfig(iterations=10, future_steps=2, use_chronos=False)
        y = sample()
        altered = y.copy()
        altered.iloc[-24:] *= 2
        first = run_experiment(y, config)
        second = run_experiment(altered, config)
        # Les valeurs observées changent, les prédictions hors échantillon restent identiques.
        pd.testing.assert_frame_equal(
            first["predictions"]["test"].drop(columns="Observé"),
            second["predictions"]["test"].drop(columns="Observé"),
        )
        self.assertEqual(
            first["metadata"]["selected_on_validation"],
            second["metadata"]["selected_on_validation"],
        )
        self.assertEqual(len(first["scores"]), 10)
        self.assertEqual(set(first["future"].columns), {*config.model_names, BASELINE})
        with TemporaryDirectory() as folder:
            destination = save_experiment(first, Path(folder))
            metadata = json.loads((destination / "metadata.json").read_text())
            self.assertEqual(metadata["config"]["seed"], 42)
            self.assertTrue((destination / "test_predictions.csv").exists())

    def test_failed_model_is_reported_without_substitution(self):
        def failed(*args, **kwargs):
            raise ValueError("Échec simulé")

        with patch("brvm_forecasting.training.experiment.fit_forecast", failed):
            result = run_experiment(sample(), ForecastConfig(use_chronos=False))
        self.assertEqual(result["metadata"]["selected_on_validation"], BASELINE)
        self.assertEqual(
            result["predictions"]["test"].columns.tolist(), ["Observé", BASELINE]
        )
        self.assertEqual((result["logs"]["Statut"] == "Échec").sum(), 12)

    def test_catboost_replaces_previous_estimator(self):
        from brvm_forecasting.models.registry import FORECASTERS

        self.assertIn("CatBoost", MODELS)
        self.assertNotIn("Gradient boosting", MODELS)
        self.assertEqual(set(FORECASTERS), set(MODELS))
        predicted, _ = fit_forecast(
            "CatBoost",
            sample(100).to_numpy(),
            5,
            ForecastConfig(iterations=10, depth=3, l2_leaf_reg=5.0),
        )
        self.assertEqual(len(predicted), 5)
        with self.assertRaises(ValueError):
            ForecastConfig(depth=9).validate()

    def test_chronos_uses_only_past_context_and_median(self):
        import torch

        from brvm_forecasting.models.chronos import forecast

        history = sample(100).to_numpy()
        config = ForecastConfig(chronos_context=32)
        with patch("brvm_forecasting.models.chronos.load_pipeline") as load:
            load.return_value.predict_quantiles.return_value = (
                torch.tensor([[[4.6], [4.7]]]),
                None,
            )
            prediction = forecast(history, 2, config)
            call = load.return_value.predict_quantiles.call_args
            np.testing.assert_allclose(
                call.args[0].numpy(), np.log(history[-32:]), rtol=1e-6
            )
            self.assertEqual(call.kwargs["prediction_length"], 2)
            self.assertEqual(call.kwargs["quantile_levels"], [0.5])
            np.testing.assert_allclose(prediction, np.exp([4.6, 4.7]), rtol=1e-6)

    def test_full_history_plot_places_predictions_only_on_test(self):
        from brvm_forecasting.visualization.charts import comparison_figure

        series = sample()
        train, validation, test = chronological_split(series, ForecastConfig())
        predictions = pd.DataFrame({"Observé": test, "Chronos": test * 1.01})
        fig = comparison_figure(
            train,
            validation,
            test,
            predictions,
            ["Chronos"],
            {"Chronos": "#d77739"},
            "#47751b",
        )
        self.assertEqual(
            [trace.name for trace in fig.data[:3]],
            ["Train réel", "Validation réelle", "Test réel"],
        )
        self.assertEqual(fig.data[-1].name, "Chronos · test prédit")
        self.assertEqual(list(fig.data[-1].x), list(test.index))
        self.assertEqual(len(fig.layout.shapes), 2)

    def test_unavailable_chronos_is_attempted_once_and_never_fabricated(self):
        from brvm_forecasting.models.chronos import ChronosLoadError

        attempted = []

        def simulate(name, history, steps, config, project=None):
            attempted.append(name)
            if name == "Chronos":
                raise ChronosLoadError("Poids inaccessibles")
            return np.repeat(history[-1], steps), []

        with patch("brvm_forecasting.training.experiment.fit_forecast", simulate):
            result = run_experiment(sample(), ForecastConfig())
        self.assertEqual(attempted.count("Chronos"), 1)
        self.assertNotIn("Chronos", result["predictions"]["test"])
        self.assertNotIn("Chronos", result["future"])
        failed = result["logs"].query("Statut == 'Échec'")
        self.assertEqual(failed["Modèle"].tolist(), ["Chronos"])
