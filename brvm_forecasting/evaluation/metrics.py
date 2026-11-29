"""Erreurs hors échantillon, dans les unités du cours."""

import numpy as np
from numpy.typing import ArrayLike


def scores(
    actual: ArrayLike, predicted: ArrayLike, training: ArrayLike
) -> dict[str, float]:
    """Mesurer les erreurs hors échantillon ; normaliser la MASE sur le seul train."""
    actual, predicted = np.asarray(actual, dtype=float), np.asarray(
        predicted, dtype=float
    )
    training = np.asarray(training, dtype=float)
    if actual.ndim != 1 or predicted.shape != actual.shape or actual.size == 0:
        raise ValueError(
            "Les observations et prévisions doivent être deux vecteurs de même longueur non nulle."
        )
    if training.ndim != 1 or training.size < 2:
        raise ValueError("La MASE nécessite au moins deux cours d’entraînement.")
    if (
        not all(np.isfinite(values).all() for values in (actual, predicted, training))
        or (actual <= 0).any()
    ):
        raise ValueError(
            "Les valeurs doivent être finies et les cours observés strictement positifs."
        )
    errors = predicted - actual
    scale = np.abs(np.diff(np.asarray(training))).mean()
    return {
        "MAE": float(np.abs(errors).mean()),
        "RMSE": float(np.sqrt(np.square(errors).mean())),
        "MAPE (%)": float(100 * np.mean(np.abs(errors / actual))),
        "MASE": float(np.abs(errors).mean() / scale) if scale > 0 else float("nan"),
        "Biais": float(errors.mean()),
    }
