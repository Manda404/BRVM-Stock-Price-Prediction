"""Exports locaux sans sérialisation exécutable des modèles."""

import json
import platform
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import yaml

from ..config.paths import resolve_path
from ..config.project import load_project_settings
from ..config.settings import ForecastConfig
from ..training.result import ExperimentResult
from .environment import package_versions
from .logging import configure_logging, logger


@logger.catch(reraise=True)
def save_experiment(result: ExperimentResult, root: str | Path | None = None) -> Path:
    """Exporter les résultats et leur provenance dans un répertoire unique."""
    configure_logging()
    log = logger.bind(run_id=result["metadata"].get("run_id", "-"))
    configured_root = (
        result["metadata"].get("project", {}).get("paths", {}).get("artifacts")
    )
    root = (
        resolve_path(root or configured_root)
        if root or configured_root
        else load_project_settings().artifacts
    )
    run = Path(root) / (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
    )
    run.mkdir(parents=True, exist_ok=False)
    log.info("Début de l’export : {}", run)
    for phase, values in result["predictions"].items():
        values.to_csv(run / f"{phase}_predictions.csv")
    for name in ("scores", "future", "logs"):
        result[name].to_csv(run / f"{name}.csv")
    metadata = {
        **result["metadata"],
        "python": platform.python_version(),
        "versions": package_versions(),
    }
    (run / "metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    resolved = {
        "project": result["metadata"].get("project", {}),
        "forecasting": ForecastConfig(**result["metadata"]["config"]).to_yaml_dict(),
    }
    (run / "configuration.yaml").write_text(
        yaml.safe_dump(resolved, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    log.info("Export terminé : {}", run)
    return run
