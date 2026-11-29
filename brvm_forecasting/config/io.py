"""Lecture YAML sûre : structure explicite, clés dupliquées interdites."""

from pathlib import Path
from typing import Any

import yaml


class UniqueKeyLoader(yaml.SafeLoader):
    """Refuser les clés dupliquées plutôt que d'écraser silencieusement une valeur."""


def _mapping(loader: UniqueKeyLoader, node: yaml.MappingNode) -> dict[str, Any]:
    """Construire une table YAML après contrôle d'unicité de ses clés."""
    result = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node)
        if not isinstance(key, str):
            raise ValueError("Les clés YAML doivent être des chaînes.")
        if key in result:
            raise ValueError(f"Clé YAML dupliquée : {key}")
        result[key] = loader.construct_object(value_node)
    return result


UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping
)


def read_yaml(path: Path) -> dict[str, Any]:
    """Lire un document YAML non vide dont la racine est une table."""
    try:
        values = yaml.load(path.read_text(encoding="utf-8"), Loader=UniqueKeyLoader)
    except yaml.YAMLError as error:
        raise ValueError(f"YAML invalide dans {path.name} : {error}") from error
    if not isinstance(values, dict) or not values:
        raise ValueError(f"{path.name} doit contenir une table YAML non vide.")
    return values
