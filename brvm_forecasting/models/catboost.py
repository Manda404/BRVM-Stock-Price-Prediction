"""CatBoost sur variations retardées, avec projection récursive."""

import numpy as np
from catboost import CatBoostRegressor

from ..config.project import ProjectSettings, load_project_settings
from ..config.settings import ForecastConfig
from ..features.lags import lagged_training
from .recursive import recursive_forecast


def forecast(
    values: np.ndarray,
    steps: int,
    config: ForecastConfig,
    project: ProjectSettings | None = None,
) -> np.ndarray:
    """Apprendre les variations retardées avec CatBoost, puis prévoir récursivement."""
    x, y = lagged_training(values, config.lags)
    fitted = CatBoostRegressor(
        iterations=config.iterations,
        learning_rate=config.learning_rate,
        depth=config.depth,
        l2_leaf_reg=config.l2_leaf_reg,
        loss_function="RMSE",
        random_seed=config.seed,
        has_time=True,
        task_type="CPU",
        thread_count=(project or load_project_settings()).cpu_threads,
        use_best_model=False,
        allow_writing_files=False,
        verbose=False,
    ).fit(x, y)
    return recursive_forecast(fitted, values, steps, config.lags)
