"""Empreinte des valeurs et des dates utilisées par une expérience."""

import hashlib

import pandas as pd


def data_fingerprint(series: pd.Series) -> str:
    """Calculer l’empreinte SHA-256 des dates, valeurs et nom de la série."""
    return hashlib.sha256(series.to_csv().encode()).hexdigest()
