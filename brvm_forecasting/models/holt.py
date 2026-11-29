"""Lissage exponentiel à tendance amortie sur les logarithmes."""

import numpy as np
from statsmodels.tsa.holtwinters import Holt

from ..config.project import ProjectSettings
from ..config.settings import ForecastConfig


def forecast(
    values: np.ndarray,
    steps: int,
    config: ForecastConfig,
    project: ProjectSettings | None = None,
) -> np.ndarray:
    """Ajuster une tendance amortie sur les log-cours et la projeter."""
    fitted = Holt(
        np.log(values), damped_trend=True, initialization_method="estimated"
    ).fit(damping_trend=config.damping, optimized=True)
    if not fitted.mle_retvals.success:
        raise ValueError("Holt : optimisation non convergente.")
    return np.exp(fitted.forecast(steps))
