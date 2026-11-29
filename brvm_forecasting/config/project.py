"""Schéma validé des données, chemins et ressources d'exécution."""

import os
from dataclasses import asdict, dataclass
from pathlib import Path

from .io import read_yaml
from .paths import resolve_path


@dataclass(frozen=True)
class DataSettings:
    """Définir le contrat des colonnes du fichier CSV source."""

    path: Path
    separator: str
    encoding: str
    date_column: str
    price_column: str
    volume_column: str


@dataclass(frozen=True)
class ProjectSettings:
    """Conserver les chemins résolus et les ressources de calcul autorisées."""

    data: DataSettings
    artifacts: Path
    model_cache: Path
    cpu_threads: int

    def to_dict(self) -> dict[str, object]:
        """Exporter le contrat des données et les chemins effectivement résolus."""
        data = asdict(self.data)
        data["path"] = str(self.data.path)
        return {
            "data": data,
            "paths": {
                "artifacts": str(self.artifacts),
                "model_cache": str(self.model_cache),
            },
            "runtime": {"cpu_threads": self.cpu_threads},
        }


def load_project_settings(path: str | Path | None = None) -> ProjectSettings:
    """Charger project.yaml ou BRVM_PROJECT_CONFIG et refuser tout champ inconnu."""
    source = resolve_path(
        path or os.environ.get("BRVM_PROJECT_CONFIG", "configs/project.yaml")
    )
    document = read_yaml(source)
    expected = {
        "data": {
            "path",
            "separator",
            "encoding",
            "date_column",
            "price_column",
            "volume_column",
        },
        "paths": {"artifacts", "model_cache"},
        "runtime": {"cpu_threads"},
    }
    if set(document) != set(expected):
        raise ValueError("project.yaml doit définir uniquement data, paths et runtime.")
    for section, keys in expected.items():
        if not isinstance(document[section], dict) or set(document[section]) != keys:
            raise ValueError(
                f"Champs de configuration invalides pour {section} ; attendus : {sorted(keys)}."
            )
    data, paths, runtime = document["data"], document["paths"], document["runtime"]
    for name, value in {**data, **paths}.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"Le champ {name} doit être une chaîne non vide.")
    if len(data["separator"]) != 1:
        raise ValueError("Le séparateur CSV doit comporter un caractère.")
    if len({data["date_column"], data["price_column"], data["volume_column"]}) != 3:
        raise ValueError("Les trois noms de colonnes doivent être distincts.")
    threads = runtime["cpu_threads"]
    if type(threads) is not int or not 1 <= threads <= 32:
        raise ValueError("cpu_threads doit être un entier compris entre 1 et 32.")
    return ProjectSettings(
        data=DataSettings(**{**data, "path": resolve_path(data["path"])}),
        artifacts=resolve_path(paths["artifacts"]),
        model_cache=resolve_path(paths["model_cache"]),
        cpu_threads=threads,
    )
