"""Retards des variations logarithmiques : aucune variable contemporaine."""

import numpy as np


def lagged_training(prices: np.ndarray, lags: int) -> tuple[np.ndarray, np.ndarray]:
    """Construire les retards des log-rendements ; chaque cible suit ses variables."""
    changes = np.diff(np.log(np.asarray(prices, dtype=float)))
    x = np.asarray([changes[i - lags : i][::-1] for i in range(lags, len(changes))])
    y = changes[lags:]
    return x, y
