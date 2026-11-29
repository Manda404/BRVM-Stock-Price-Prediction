"""Chronos-Bolt préentraîné : contexte passé uniquement, sans fine-tuning."""

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from chronos import BaseChronosPipeline
import os

import numpy as np

from ..config.project import ProjectSettings, load_project_settings
from ..config.settings import ForecastConfig
from ..tracking.logging import logger

_REVISIONS = {}


class ChronosLoadError(RuntimeError):
    """Poids ou dépendances indisponibles avant toute inférence."""


@lru_cache(maxsize=1)
def load_pipeline(
    model_id: str, revision: str, cache_dir: str, cpu_threads: int
) -> "BaseChronosPipeline":
    """Charger et mémoriser les poids publics de Chronos sur le CPU configuré."""
    # Imports et poids différés jusqu'à l'évaluation explicite du modèle.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    import torch
    from chronos import BaseChronosPipeline

    torch.set_num_threads(cpu_threads)
    cache = Path(cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    options = dict(
        revision=revision,
        device_map="cpu",
        torch_dtype=torch.float32,
        cache_dir=str(cache),
    )
    logger.info(
        "Chargement Chronos : {} / révision {} / cache {}", model_id, revision, cache
    )
    try:
        pipeline = BaseChronosPipeline.from_pretrained(
            model_id, local_files_only=True, **options
        )
    except OSError:
        logger.info("Poids absents du cache : téléchargement Chronos")
        pipeline = BaseChronosPipeline.from_pretrained(model_id, **options)
    _REVISIONS[(model_id, revision, cache_dir)] = getattr(
        pipeline.model.config, "_commit_hash", None
    )
    logger.info("Checkpoint Chronos chargé sur CPU")
    return pipeline


def forecast(
    values: np.ndarray,
    steps: int,
    config: ForecastConfig,
    project: ProjectSettings | None = None,
) -> np.ndarray:
    """Prédire la médiane Chronos à partir du seul contexte passé disponible."""
    import torch

    project = project or load_project_settings()
    try:
        pipeline = load_pipeline(
            config.chronos_model_id,
            config.chronos_revision,
            str(project.model_cache),
            project.cpu_threads,
        )
    except (OSError, ImportError, ValueError) as error:
        raise ChronosLoadError(
            f"Chargement de Chronos impossible. Le premier lancement nécessite Internet et les poids du modèle : {error}"
        ) from error
    context = torch.tensor(
        np.log(values[-config.chronos_context :]), dtype=torch.float32
    )
    with torch.inference_mode():
        quantiles, _ = pipeline.predict_quantiles(
            context,
            prediction_length=steps,
            quantile_levels=[0.5],
            limit_prediction_length=False,
        )
    # Médiane sur échelle logarithmique, convertie en FCFA sans cours futurs.
    return np.exp(quantiles[0, :, 0].detach().cpu().numpy()).astype(float)


def checkpoint_metadata(
    config: ForecastConfig, project: ProjectSettings | None = None
) -> dict[str, object]:
    """Décrire le checkpoint et la révision utilisés pour tracer l’inférence."""
    project = project or load_project_settings()
    return {
        "model_id": config.chronos_model_id,
        "requested_revision": config.chronos_revision,
        "resolved_revision": _REVISIONS.get(
            (config.chronos_model_id, config.chronos_revision, str(project.model_cache))
        ),
        "mode": "zero-shot",
        "context_length": config.chronos_context,
        "point_forecast": "median",
        "input": "log-price",
    }
