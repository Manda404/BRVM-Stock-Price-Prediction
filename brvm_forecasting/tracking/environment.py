"""Collecter la provenance logicielle sans rendre l'export dépendant des métadonnées."""

from collections.abc import Iterable
from importlib.metadata import PackageNotFoundError, version

from .logging import logger

RUNTIME_DISTRIBUTIONS = (
    "numpy",
    "pandas",
    "statsmodels",
    "catboost",
    "chronos-forecasting",
    "torch",
    "pyyaml",
    "loguru",
)


def package_versions(
    names: Iterable[str] = RUNTIME_DISTRIBUTIONS,
) -> dict[str, str | None]:
    """Enregistrer les versions disponibles ; signaler par None toute métadonnée absente."""
    versions: dict[str, str | None] = {}
    for name in names:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
            logger.warning("Métadonnées de distribution introuvables : {}.", name)
    return versions
