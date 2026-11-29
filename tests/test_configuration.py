"""Contrats de configuration, portabilité des chemins et validation des entrées."""

import ast
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np
import yaml

from brvm_forecasting.config.paths import project_root
from brvm_forecasting.config.project import load_project_settings
from brvm_forecasting.config.settings import ForecastConfig
from brvm_forecasting.data.loading import load_data
from brvm_forecasting.evaluation.metrics import scores

ROOT = project_root()


class ConfigurationTests(TestCase):
    def test_defaults_match_yaml_and_partial_override(self):
        defaults = yaml.safe_load((ROOT / "configs/forecasting.yaml").read_text())
        self.assertEqual(ForecastConfig.from_yaml().to_yaml_dict(), defaults)
        config = ForecastConfig.from_yaml("configs/local_models.yaml")
        self.assertFalse(config.use_chronos)
        self.assertEqual(config.depth, defaults["catboost"]["depth"])

    def test_unknown_duplicate_and_unsafe_yaml_are_rejected(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "invalid.yaml"
            for text in (
                "catboost:\n  depht: 4",
                "catboost:\n  depth: 3\n  depth: 4",
                '!!python/object/apply:os.system ["echo forbidden"]',
                "[]",
                "{}",
            ):
                with self.subTest(text=text):
                    path.write_text(text)
                    with self.assertRaises(ValueError):
                        ForecastConfig.from_yaml(path)

    def test_types_and_nonfinite_parameters_are_rejected(self):
        for params in (
            {"depth": True},
            {"use_chronos": "false"},
            {"lags": 3.5},
            {"learning_rate": float("nan")},
            {"damping": float("inf")},
        ):
            with self.subTest(params=params), self.assertRaises(ValueError):
                ForecastConfig(**params).validate()

    def test_paths_and_data_are_independent_of_working_directory(self):
        before = load_project_settings()
        previous = Path.cwd()
        try:
            with TemporaryDirectory() as folder:
                os.chdir(folder)
                current = load_project_settings()
                frame, quality = load_data()
                self.assertEqual(current, before)
                self.assertEqual(quality["rows"], 251)
                self.assertEqual(len(frame), 250)
        finally:
            os.chdir(previous)

    def test_custom_paths_schema_and_cpu_threads(self):
        document = yaml.safe_load((ROOT / "configs/project.yaml").read_text())
        document["paths"]["artifacts"] = "artifacts/custom"
        document["runtime"]["cpu_threads"] = 1
        document["data"]["price_column"] = "Close"
        document["data"]["volume_column"] = "Quantity"
        document["data"]["date_column"] = "Date"
        with TemporaryDirectory() as folder:
            path = Path(folder) / "project.yaml"
            path.write_text(yaml.safe_dump(document))
            settings = load_project_settings(path)
            source = Path(folder) / "prices.csv"
            source.write_text(
                "Date;Close;Quantity\n2026-01-01;100;2\n2026-01-02;inf;3\n2026-01-03;120;inf\n"
            )
            frame, quality = load_data(source, settings.data)
            self.assertEqual(settings.artifacts, ROOT / "artifacts/custom")
            self.assertEqual(settings.cpu_threads, 1)
            self.assertEqual(quality["excluded"], 1)
            self.assertEqual(quality["missing_volume"], 1)
            self.assertEqual(frame.columns.tolist(), ["Close", "Quantity"])

    def test_invalid_project_root_is_explicit(self):
        with TemporaryDirectory() as folder:
            with patch.dict(os.environ, {"BRVM_PROJECT_ROOT": folder}):
                with self.assertRaises(ValueError):
                    project_root()

    def test_metric_shapes_are_checked(self):
        with self.assertRaises(ValueError):
            scores([10.0, 20.0], [[10.0], [20.0]], [1.0, 2.0])
        self.assertTrue(np.isnan(scores([10.0], [10.0], [1.0, 1.0])["MASE"]))

    def test_functions_have_concise_docstrings_and_annotations(self):
        for path in (ROOT / "brvm_forecasting").rglob("*.py"):
            for node in ast.walk(ast.parse(path.read_text())):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    with self.subTest(module=path.name, function=node.name):
                        doc = ast.get_docstring(node)
                        self.assertTrue(doc)
                        self.assertLessEqual(len(doc.splitlines()), 8)
                        self.assertIsNotNone(node.returns)
                        for argument in (
                            *node.args.posonlyargs,
                            *node.args.args,
                            *node.args.kwonlyargs,
                        ):
                            if argument.arg not in ("self", "cls"):
                                self.assertIsNotNone(argument.annotation)

    def test_project_settings_reach_models_and_export(self):
        from dataclasses import replace

        import pandas as pd

        from brvm_forecasting.tracking.artifacts import save_experiment
        from brvm_forecasting.training.experiment import run_experiment

        project = replace(load_project_settings(), cpu_threads=1)
        config = ForecastConfig(use_chronos=False)
        series = pd.Series(
            np.arange(100.0, 220.0), index=pd.bdate_range("2026-01-01", periods=120)
        )
        seen = []

        def forecast(name, history, steps, config, project=None):
            seen.append(project.cpu_threads)
            return np.repeat(history[-1], steps), []

        with patch("brvm_forecasting.training.experiment.fit_forecast", forecast):
            result = run_experiment(series, config, project=project)
        self.assertEqual(set(seen), {1})
        with TemporaryDirectory() as folder:
            output = save_experiment(result, Path(folder))
            resolved = yaml.safe_load((output / "configuration.yaml").read_text())
            self.assertEqual(resolved["forecasting"], config.to_yaml_dict())
            self.assertEqual(resolved["project"]["runtime"]["cpu_threads"], 1)

    def test_missing_distribution_metadata_does_not_break_export(self):
        import json
        from importlib.metadata import PackageNotFoundError, version

        import pandas as pd

        from brvm_forecasting.tracking.artifacts import save_experiment
        from brvm_forecasting.tracking.environment import package_versions
        from brvm_forecasting.training.experiment import run_experiment

        series = pd.Series(
            np.arange(100.0, 220.0), index=pd.bdate_range("2026-01-01", periods=120)
        )
        result = run_experiment(
            series, ForecastConfig(use_chronos=False, iterations=10)
        )

        def missing(name):
            if name == "catboost":
                raise PackageNotFoundError(name)
            return version(name)

        with TemporaryDirectory() as folder:
            with patch(
                "brvm_forecasting.tracking.environment.version", side_effect=missing
            ):
                output = save_experiment(result, Path(folder))
            metadata = json.loads((output / "metadata.json").read_text())
            self.assertIsNone(metadata["versions"]["catboost"])
            self.assertNotIn("scikit-learn", metadata["versions"])
            self.assertTrue((output / "test_predictions.csv").exists())
            self.assertTrue((output / "configuration.yaml").exists())
        self.assertIsNone(package_versions(["scikit-learn"])["scikit-learn"])
