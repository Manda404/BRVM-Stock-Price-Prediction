"""Interface commune : ajuster un algorithme, prévoir et vérifier sa sortie."""

import warnings

import numpy as np

from ..config.project import ProjectSettings, load_project_settings
from ..config.settings import ForecastConfig
from ..tracking.logging import logger
from . import arima, catboost, chronos, holt, theta

FORECASTERS = {
    "ARIMA": arima.forecast,
    "Holt amorti": holt.forecast,
    "Theta": theta.forecast,
    "CatBoost": catboost.forecast,
    "Chronos": chronos.forecast,
}


def fit_forecast(
    name: str,
    history: np.ndarray,
    steps: int,
    config: ForecastConfig,
    project: ProjectSettings | None = None,
) -> tuple[np.ndarray, list[str]]:
    """Ajuster un modèle, capturer ses avertissements et valider ses prévisions."""
    if name not in FORECASTERS:
        raise ValueError(f"Modèle inconnu : {name}")
    config.validate()
    values = np.asarray(history, dtype=float)
    if type(steps) is not int or steps < 1:
        raise ValueError("L’horizon doit être un entier strictement positif.")
    if (
        values.ndim != 1
        or values.size < 2
        or not np.isfinite(values).all()
        or (values <= 0).any()
    ):
        raise ValueError(
            "L’historique doit être un vecteur de cours finis et strictement positifs."
        )
    logger.debug("Ajustement {} : {} cours, horizon {}", name, len(values), steps)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        prediction = np.asarray(
            FORECASTERS[name](
                values, steps, config, project or load_project_settings()
            ),
            dtype=float,
        )
        if (
            prediction.shape != (steps,)
            or not np.isfinite(prediction).all()
            or (prediction <= 0).any()
        ):
            raise ValueError(
                "Prévisions non finies ou non positives : modèle non exploitable."
            )
        messages = sorted({str(w.message) for w in caught})
    logger.debug("Prévisions {} validées : {} valeurs", name, len(prediction))
    return prediction, messages
