"""Découpage contigu, sans mélange ni remplissage de dates."""

import math

import numpy as np
import pandas as pd

from ..config.settings import ForecastConfig


def chronological_split(
    series: pd.Series, config: ForecastConfig
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Découper des dates uniques en trois blocs contigus sans mélange temporel."""
    config.validate()
    if (
        not isinstance(series.index, pd.DatetimeIndex)
        or not series.index.is_monotonic_increasing
        or series.index.has_duplicates
    ):
        raise ValueError(
            "La série doit avoir des dates uniques, triées par ordre croissant."
        )
    if (
        series.isna().any()
        or not np.isfinite(series.to_numpy(dtype=float)).all()
        or (series <= 0).any()
    ):
        raise ValueError(
            "Les cours doivent être finis, positifs et sans valeur manquante."
        )
    n_test = math.ceil(len(series) * config.test_fraction)
    n_validation = math.ceil(len(series) * config.validation_fraction)
    n_train = len(series) - n_test - n_validation
    if n_train < max(50, config.lags + 25) or min(n_test, n_validation) < 10:
        raise ValueError(
            "Historique insuffisant : au moins 50 cours de train et 10 par bloc de validation/test sont requis. Élargissez la période."
        )
    return (
        series.iloc[:n_train].copy(),
        series.iloc[n_train : n_train + n_validation].copy(),
        series.iloc[n_train + n_validation :].copy(),
    )
