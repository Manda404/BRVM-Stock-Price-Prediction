"""Contrat de résultat partagé entre calcul, visualisation et exports."""

from typing import Any, TypedDict

import pandas as pd


class ExperimentResult(TypedDict):
    """Décrire les tables et métadonnées produites par une expérience."""

    predictions: dict[str, pd.DataFrame]
    scores: pd.DataFrame
    future: pd.DataFrame
    logs: pd.DataFrame
    metadata: dict[str, Any]
