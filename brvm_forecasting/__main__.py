"""Exécuter une expérience reproductible depuis des fichiers YAML."""

import argparse
from pathlib import Path

from .config.project import load_project_settings
from .config.settings import ForecastConfig
from .data.loading import load_data
from .tracking.artifacts import save_experiment
from .tracking.logging import configure_logging, logger
from .training.experiment import run_experiment


def main() -> None:
    """Charger les configurations, évaluer les modèles et exporter l'expérience."""
    configure_logging()
    logger.info("Démarrage de la commande de forecasting")
    parser = argparse.ArgumentParser(
        description="Forecasting BRVM avec découpage chronologique."
    )
    parser.add_argument(
        "--config", type=Path, help="YAML des paramètres de l’expérience."
    )
    parser.add_argument(
        "--project-config", type=Path, help="YAML des données et des chemins."
    )
    parser.add_argument(
        "--csv", type=Path, help="Remplacer le fichier source configuré."
    )
    parser.add_argument(
        "--output", type=Path, help="Remplacer le répertoire de résultats configuré."
    )
    args = parser.parse_args()
    try:
        settings = load_project_settings(args.project_config)
        config = ForecastConfig.from_yaml(args.config)
        frame, quality = load_data(args.csv, settings.data)
        logger.info(
            "Données : {} lignes, {} exclues.", quality["rows"], quality["excluded"]
        )
        result = run_experiment(
            frame[settings.data.price_column], config, project=settings
        )
        folder = save_experiment(result, args.output or settings.artifacts)
    except (OSError, ValueError) as error:
        logger.exception("Échec de la commande de forecasting")
        parser.error(str(error))
    print(result["scores"].round(3).to_string(index=False))
    logger.info(
        "Sélection validation : {}", result["metadata"]["selected_on_validation"]
    )
    logger.info("Exports : {}", folder)
    logger.complete()


if __name__ == "__main__":
    main()
