"""Configuration de forecasting typée, alimentée exclusivement par les fichiers YAML."""

import math
from dataclasses import asdict, dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, get_type_hints

from .io import read_yaml
from .paths import resolve_path

MODELS = ("ARIMA", "Holt amorti", "Theta", "CatBoost", "Chronos")
BASELINE = "Naïf constant"

_FIELD_PATHS = {
    "validation_fraction": ("split", "validation_fraction"),
    "test_fraction": ("split", "test_fraction"),
    "arima_p": ("arima", "p"),
    "arima_d": ("arima", "d"),
    "arima_q": ("arima", "q"),
    "arima_maxiter": ("arima", "max_iterations"),
    "damping": ("holt", "damping"),
    "theta": ("theta", "coefficient"),
    "lags": ("catboost", "lags"),
    "iterations": ("catboost", "iterations"),
    "learning_rate": ("catboost", "learning_rate"),
    "depth": ("catboost", "depth"),
    "l2_leaf_reg": ("catboost", "l2_leaf_reg"),
    "future_steps": ("forecast", "future_steps"),
    "seed": ("forecast", "seed"),
    "use_chronos": ("chronos", "enabled"),
    "chronos_model_id": ("chronos", "model_id"),
    "chronos_context": ("chronos", "context_length"),
    "chronos_revision": ("chronos", "revision"),
}


def _flatten(document: dict[str, Any]) -> dict[str, Any]:
    """Traduire les sections YAML en champs et refuser les paramètres inconnus."""
    result = {}
    reverse = {path: name for name, path in _FIELD_PATHS.items()}
    for section, values in document.items():
        if section not in {path[0] for path in reverse} or not isinstance(values, dict):
            raise ValueError(f"Section de forecasting inconnue ou invalide : {section}")
        for key, value in values.items():
            if (section, key) not in reverse:
                raise ValueError(f"Paramètre inconnu : {section}.{key}")
            result[reverse[(section, key)]] = value
    return result


@lru_cache(maxsize=4)
def _defaults(path: str, modified: int) -> dict[str, Any]:
    """Lire les paramètres de référence ; invalider le cache si le YAML change."""
    values = _flatten(read_yaml(Path(path)))
    if set(values) != set(_FIELD_PATHS):
        raise ValueError(
            "Le fichier forecasting.yaml doit définir tous les paramètres de référence."
        )
    return values


def _default(name: str) -> Any:
    """Obtenir une valeur de référence sans dupliquer ses paramètres en Python."""
    path = resolve_path("configs/forecasting.yaml")
    return _defaults(str(path), path.stat().st_mtime_ns)[name]


@dataclass(frozen=True)
class ForecastConfig:
    """Définir les paramètres résolus d'une expérience, exportables sans mutation."""

    validation_fraction: float = field(
        default_factory=lambda: _default("validation_fraction")
    )
    test_fraction: float = field(default_factory=lambda: _default("test_fraction"))
    arima_p: int = field(default_factory=lambda: _default("arima_p"))
    arima_d: int = field(default_factory=lambda: _default("arima_d"))
    arima_q: int = field(default_factory=lambda: _default("arima_q"))
    arima_maxiter: int = field(default_factory=lambda: _default("arima_maxiter"))
    damping: float = field(default_factory=lambda: _default("damping"))
    theta: float = field(default_factory=lambda: _default("theta"))
    lags: int = field(default_factory=lambda: _default("lags"))
    iterations: int = field(default_factory=lambda: _default("iterations"))
    learning_rate: float = field(default_factory=lambda: _default("learning_rate"))
    depth: int = field(default_factory=lambda: _default("depth"))
    l2_leaf_reg: float = field(default_factory=lambda: _default("l2_leaf_reg"))
    future_steps: int = field(default_factory=lambda: _default("future_steps"))
    seed: int = field(default_factory=lambda: _default("seed"))
    use_chronos: bool = field(default_factory=lambda: _default("use_chronos"))
    chronos_model_id: str = field(default_factory=lambda: _default("chronos_model_id"))
    chronos_context: int = field(default_factory=lambda: _default("chronos_context"))
    chronos_revision: str = field(default_factory=lambda: _default("chronos_revision"))

    @property
    def model_names(self) -> tuple[str, ...]:
        """Retourner les modèles actifs, dans l'ordre stable de comparaison."""
        return (
            MODELS
            if self.use_chronos
            else tuple(name for name in MODELS if name != "Chronos")
        )

    @classmethod
    def from_yaml(cls, path: str | Path | None = None) -> "ForecastConfig":
        """Appliquer un YAML d'expérience aux valeurs de référence puis valider."""
        overrides = _flatten(read_yaml(resolve_path(path))) if path is not None else {}
        config = cls(**overrides)
        config.validate()
        return config

    def validate(self) -> None:
        """Contrôler les types et bornes avant tout découpage ou entraînement."""
        for name, expected in get_type_hints(type(self)).items():
            value = getattr(self, name)
            if expected is float:
                valid = (
                    not isinstance(value, bool)
                    and isinstance(value, (int, float))
                    and math.isfinite(value)
                )
            else:
                valid = type(value) is expected
            if not valid:
                raise ValueError(
                    f"{name} doit être de type {expected.__name__}, avec une valeur finie."
                )
        if self.chronos_model_id not in {
            "amazon/chronos-bolt-tiny",
            "amazon/chronos-bolt-mini",
            "amazon/chronos-bolt-small",
            "amazon/chronos-bolt-base",
        }:
            raise ValueError(
                "Le checkpoint doit être un modèle public Chronos-Bolt pris en charge."
            )
        if not 50 <= self.arima_maxiter <= 2000:
            raise ValueError("arima.max_iterations doit être compris entre 50 et 2000.")
        if (
            not (32 <= self.chronos_context <= 2048)
            or not self.chronos_revision.strip()
        ):
            raise ValueError("Contexte ou révision Chronos invalide.")
        if not (
            0.1 <= self.validation_fraction <= 0.3 and 0.1 <= self.test_fraction <= 0.3
        ):
            raise ValueError(
                "Validation et test doivent représenter chacun 10 à 30 % des données."
            )
        if not (
            0 <= self.arima_p <= 5 and 0 <= self.arima_d <= 2 and 0 <= self.arima_q <= 5
        ):
            raise ValueError("Ordres ARIMA invalides.")
        if not (0.8 <= self.damping <= 0.999 and 1 <= self.theta <= 10):
            raise ValueError("Amortissement ou paramètre Theta invalide.")
        if not (
            2 <= self.lags <= 30
            and 10 <= self.iterations <= 500
            and 0.0001 <= self.learning_rate <= 0.5
        ):
            raise ValueError("Paramètres CatBoost invalides.")
        if not (
            2 <= self.depth <= 8
            and 0 <= self.l2_leaf_reg <= 30
            and 1 <= self.future_steps <= 30
        ):
            raise ValueError("Complexité du modèle ou horizon invalide.")

        if not 0 <= self.seed <= 2**32 - 1:
            raise ValueError("seed doit être compris entre 0 et 2**32 − 1.")

    def to_yaml_dict(self) -> dict[str, dict[str, Any]]:
        """Regrouper les paramètres résolus selon le schéma YAML des expériences."""
        result: dict[str, dict[str, Any]] = {}
        for name, (section, key) in _FIELD_PATHS.items():
            result.setdefault(section, {})[key] = getattr(self, name)
        return result

    def to_dict(self) -> dict[str, Any]:
        """Exporter la configuration résolue pour tracer précisément l'expérience."""
        return asdict(self)
