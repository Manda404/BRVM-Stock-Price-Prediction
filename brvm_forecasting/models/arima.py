"""ARIMA sur les logarithmes, normalisé avec le seul historique d'ajustement."""

import numpy as np
from statsmodels.tsa.arima.model import ARIMA

from ..config.project import ProjectSettings
from ..config.settings import ForecastConfig


def forecast(
    values: np.ndarray,
    steps: int,
    config: ForecastConfig,
    project: ProjectSettings | None = None,
) -> np.ndarray:
    """Ajuster ARIMA sur les log-cours normalisés et prévoir les prochains pas."""
    logs = np.log(values)
    scale = float(np.std(np.diff(logs))) or 1.0
    target = (logs - logs[0]) / scale
    fitted = ARIMA(target, order=(config.arima_p, config.arima_d, config.arima_q)).fit(
        method_kwargs={"maxiter": config.arima_maxiter}
    )
    if not fitted.mle_retvals.get("converged", True):
        raise ValueError(
            "ARIMA : optimisation non convergente. Essayez des ordres plus simples."
        )
    return np.exp(logs[0] + scale * fitted.forecast(steps))
