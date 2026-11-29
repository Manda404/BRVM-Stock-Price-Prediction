"""Charger les cours selon le contrat CSV défini dans la configuration du projet."""

from pathlib import Path
from typing import TypedDict

import numpy as np
import pandas as pd

from ..config.paths import resolve_path
from ..config.project import DataSettings, load_project_settings
from ..tracking.logging import configure_logging, logger


class QualityReport(TypedDict):
    """Compter les observations source, les exclusions et les volumes invalides."""

    rows: int
    excluded: int
    missing_volume: int


@logger.catch(reraise=True)
def load_data(
    path: str | Path | None = None,
    settings: DataSettings | None = None,
) -> tuple[pd.DataFrame, QualityReport]:
    """Lire les cours, exclure les prix invalides et refuser les dates dupliquées.

    Les volumes invalides restent manquants ; aucune valeur n'est interpolée.
    """
    configure_logging()
    settings = settings or load_project_settings().data
    source = resolve_path(path) if path is not None else settings.path
    logger.info("Chargement du CSV : {}", source)
    raw = pd.read_csv(source, sep=settings.separator, encoding=settings.encoding)
    date, price, volume = (
        settings.date_column,
        settings.price_column,
        settings.volume_column,
    )
    columns = [date, price, volume]
    if not set(columns).issubset(raw.columns):
        raise ValueError(f"Colonnes CSV attendues : {columns}.")
    data = raw[columns].copy()
    data[date] = pd.to_datetime(data[date], errors="coerce")
    for column in (price, volume):
        data[column] = pd.to_numeric(data[column], errors="coerce")
    invalid = data[date].isna() | ~np.isfinite(data[price]) | data[price].le(0)
    excluded = int(invalid.sum())
    data = data.loc[~invalid].sort_values(date)
    if data[date].duplicated().any():
        raise ValueError("Dates dupliquées : corrigez le CSV avant de poursuivre.")
    invalid_volume = ~np.isfinite(data[volume]) | data[volume].lt(0)
    data.loc[invalid_volume, volume] = np.nan
    logger.info(
        "Données validées : {} lignes source, {} cours conservés", len(raw), len(data)
    )
    if excluded or invalid_volume.any():
        logger.warning(
            "Qualité des données : {} cours exclus, {} volumes invalides",
            excluded,
            int(invalid_volume.sum()),
        )
    return data.set_index(date), {
        "rows": len(raw),
        "excluded": excluded,
        "missing_volume": int(invalid_volume.sum()),
    }
