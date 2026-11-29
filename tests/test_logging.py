"""Vérifier les traces persistantes, l'interception et l'absence de doublons."""

import logging
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from brvm_forecasting.tracking.logging import (
    configure_logging,
    experiment_scope,
    load_logging_settings,
    logger,
)


class LoggingTests(TestCase):
    def test_file_standard_logs_and_exceptions_without_duplicates(self):
        original = load_logging_settings()
        with TemporaryDirectory() as folder:
            target = Path(folder) / "BRVM-Stock-Price-Prediction.log"
            custom = replace(original, path=target, console=False)
            try:
                configure_logging(custom)
                configure_logging(custom)
                with experiment_scope() as run_id:
                    logger.info("événement_unique_BRVM")
                    logging.getLogger("brvm_test_standard").warning(
                        "avertissement_standard_BRVM"
                    )
                    try:
                        raise ValueError("erreur_volontaire_BRVM")
                    except ValueError:
                        logger.exception("exception_interceptée_BRVM")
                logger.complete()
                content = target.read_text(encoding="utf-8")
                self.assertEqual(content.count("événement_unique_BRVM"), 1)
                self.assertIn("avertissement_standard_BRVM", content)
                self.assertIn("ValueError: erreur_volontaire_BRVM", content)
                self.assertIn("run=" + run_id, content)
                self.assertIn("+01:00", content)
            finally:
                logger.complete()
                configure_logging(original)

    def test_rotation_keeps_current_log_and_compresses_archives(self):
        original = load_logging_settings()
        with TemporaryDirectory() as folder:
            target = Path(folder) / "BRVM-Stock-Price-Prediction.log"
            custom = replace(original, path=target, console=False, rotation="1 KB")
            try:
                configure_logging(custom)
                for _ in range(20):
                    logger.info("trace_rotation_{}", "x" * 100)
                logger.complete()
                self.assertTrue(target.is_file())
                self.assertTrue(list(Path(folder).glob("*.gz")))
            finally:
                logger.complete()
                configure_logging(original)
