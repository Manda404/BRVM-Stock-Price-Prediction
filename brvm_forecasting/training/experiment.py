"""Train → validation ; sélection ; refit train+validation → test intact."""

import time
from collections.abc import Callable

import numpy as np
import pandas as pd
from catboost import CatBoostError

from ..config.project import ProjectSettings, load_project_settings
from ..config.settings import BASELINE, ForecastConfig
from ..data.splitting import chronological_split
from ..evaluation.metrics import scores
from ..models import fit_forecast
from ..models.chronos import ChronosLoadError, checkpoint_metadata
from ..tracking.fingerprint import data_fingerprint
from ..tracking.logging import configure_logging, experiment_scope, logger
from .result import ExperimentResult


def run_experiment(
    series: pd.Series,
    config: ForecastConfig,
    progress: Callable[[float, str], None] | None = None,
    project: ProjectSettings | None = None,
) -> ExperimentResult:
    """Journaliser une expérience complète sous un identifiant de corrélation unique."""
    configure_logging()
    with experiment_scope() as run_id:
        logger.info("Début de l’expérience : {} observations", len(series))
        logger.debug("Paramètres résolus : {}", config.to_dict())
        try:
            result = _run_experiment(series, config, progress, project)
        except Exception:
            logger.exception("Expérience {} interrompue", run_id)
            raise
        result["metadata"]["run_id"] = run_id
        logger.info(
            "Fin de l’expérience ; référence de validation : {}",
            result["metadata"]["selected_on_validation"],
        )
        return result


def _run_experiment(
    series: pd.Series,
    config: ForecastConfig,
    progress: Callable[[float, str], None] | None = None,
    project: ProjectSettings | None = None,
) -> ExperimentResult:
    """Évaluer à origine fixe ; sélectionner sur validation avant la projection finale."""
    project = project or load_project_settings()
    names = config.model_names
    train, validation, test = chronological_split(series, config)
    logger.info(
        "Découpage : {} train, {} validation, {} test",
        len(train),
        len(validation),
        len(test),
    )
    fitting = pd.concat([train, validation])
    predictions = {
        "validation": pd.DataFrame({"Observé": validation}),
        "test": pd.DataFrame({"Observé": test}),
    }
    rows, logs = [], []
    validation_mae = {}
    unavailable = set()
    # La référence constante respecte le même horizon que les modèles.
    for phase, history, actual in [
        ("validation", train, validation),
        ("test", fitting, test),
    ]:
        pred = np.repeat(history.iloc[-1], len(actual))
        predictions[phase][BASELINE] = pred
        rows.append(
            {"Modèle": BASELINE, "Bloc": phase, **scores(actual, pred, history)}
        )
        logger.info(
            "Naïf constant / {} : MAE={:.3f}, RMSE={:.3f}",
            phase,
            rows[-1]["MAE"],
            rows[-1]["RMSE"],
        )
        if phase == "validation":
            validation_mae[BASELINE] = rows[-1]["MAE"]
    for i, name in enumerate(names):
        start = time.perf_counter()
        for phase, history, actual in [
            ("validation", train, validation),
            ("test", fitting, test),
        ]:
            if name in unavailable:
                continue
            try:
                logger.info(
                    "Modèle {} : phase {}, {} observations de contexte, horizon {}",
                    name,
                    phase,
                    len(history),
                    len(actual),
                )
                pred, messages = fit_forecast(
                    name, history.to_numpy(), len(actual), config, project=project
                )
                predictions[phase][name] = pred
                score = scores(actual, pred, history)
                logger.info(
                    "Modèle {} / {} : MAE={:.3f}, RMSE={:.3f}",
                    name,
                    phase,
                    score["MAE"],
                    score["RMSE"],
                )
                rows.append({"Modèle": name, "Bloc": phase, **score})
                if phase == "validation":
                    validation_mae[name] = score["MAE"]
                for message in messages:
                    logger.warning("{} / {} : {}", name, phase, message)
                    logs.append(
                        {
                            "Modèle": name,
                            "Étape": phase,
                            "Statut": "Avertissement",
                            "Message": message,
                        }
                    )
            except (
                ValueError,
                RuntimeError,
                CatBoostError,
                np.linalg.LinAlgError,
                OverflowError,
                FloatingPointError,
            ) as error:
                logger.exception("Échec du modèle {} / {}", name, phase)
                logs.append(
                    {
                        "Modèle": name,
                        "Étape": phase,
                        "Statut": "Échec",
                        "Message": str(error),
                    }
                )
                if isinstance(error, ChronosLoadError):
                    unavailable.add(name)
        logs.append(
            {
                "Modèle": name,
                "Étape": "Évaluation",
                "Statut": "Terminé",
                "Message": f"{time.perf_counter()-start:.2f} s",
            }
        )
        logger.info(
            "Évaluation {} terminée en {:.2f} s", name, time.perf_counter() - start
        )
        if progress:
            progress((i + 1) / len(names), name)
    selected = min(validation_mae, key=validation_mae.get)
    logger.info("Sélection sur la validation : {}", selected)
    future = pd.DataFrame(
        index=pd.RangeIndex(1, config.future_steps + 1, name="Pas futur")
    )
    future[BASELINE] = series.iloc[-1]
    for name in names:
        if name in unavailable:
            continue
        try:
            logger.info(
                "Projection {} : {} observations futures", name, config.future_steps
            )
            future[name], messages = fit_forecast(
                name, series.to_numpy(), config.future_steps, config, project=project
            )
            for message in messages:
                logger.warning("{} / projection : {}", name, message)
                logs.append(
                    {
                        "Modèle": name,
                        "Étape": "Projection",
                        "Statut": "Avertissement",
                        "Message": message,
                    }
                )
        except (
            ValueError,
            RuntimeError,
            CatBoostError,
            np.linalg.LinAlgError,
            OverflowError,
            FloatingPointError,
        ) as error:
            logger.exception("Échec de la projection {}", name)
            logs.append(
                {
                    "Modèle": name,
                    "Étape": "Projection",
                    "Statut": "Échec",
                    "Message": str(error),
                }
            )
    metadata = {
        "schema_version": 2,
        "project": project.to_dict(),
        "config": config.to_dict(),
        "data_sha256": data_fingerprint(series),
        "selected_on_validation": selected,
        "protocol": "fixed_origin_recursive",
        "models": list(names),
        "chronos": checkpoint_metadata(config, project) if config.use_chronos else None,
        "splits": {
            name: {
                "count": len(values),
                "start": values.index[0].isoformat(),
                "end": values.index[-1].isoformat(),
            }
            for name, values in [
                ("train", train),
                ("validation", validation),
                ("test", test),
            ]
        },
    }
    return {
        "predictions": predictions,
        "scores": pd.DataFrame(rows),
        "future": future,
        "logs": pd.DataFrame(logs),
        "metadata": metadata,
    }
