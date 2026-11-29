"""Theta sans saisonnalité imposée, sur les logarithmes."""

import numpy as np
from statsmodels.tsa.forecasting.theta import ThetaModel

from ..config.project import ProjectSettings
from ..config.settings import ForecastConfig


def forecast(
    values: np.ndarray,
    steps: int,
    config: ForecastConfig,
    project: ProjectSettings | None = None,
) -> np.ndarray:
    """Prévoir les log-cours avec Theta sans saisonnalité imposée."""
    fitted = ThetaModel(np.log(values), deseasonalize=False).fit()
    return np.exp(fitted.forecast(steps, theta=config.theta))
