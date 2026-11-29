"""Inférence multi-pas réinjectant les variations prédites."""

from typing import Protocol

import numpy as np


class Regressor(Protocol):
    """Définir le contrat minimal nécessaire à l’inférence récursive."""

    def predict(self, values: np.ndarray) -> np.ndarray:
        """Prédire les prochaines variations à partir de lignes de variables."""
        ...


def recursive_forecast(
    estimator: Regressor, prices: np.ndarray, steps: int, lags: int
) -> np.ndarray:
    """Projeter les cours en réinjectant les variations prédites, sans cibles futures."""
    # Les valeurs prédites alimentent les retards futurs ; aucune cible test.
    history = list(np.diff(np.log(np.asarray(prices, dtype=float))))
    level = float(prices[-1])
    predictions = []
    for _ in range(steps):
        change = float(
            estimator.predict(np.asarray(history[-lags:][::-1]).reshape(1, -1))[0]
        )
        level *= np.exp(change)
        predictions.append(level)
        history.append(change)
    return np.asarray(predictions)
