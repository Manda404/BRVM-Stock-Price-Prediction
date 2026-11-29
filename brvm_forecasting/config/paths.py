"""Résolution des chemins depuis une racine unique, sans chemin machine codé en dur."""

import os
from pathlib import Path


def project_root() -> Path:
    """Trouver la racine via BRVM_PROJECT_ROOT ou le fichier pyproject.toml."""
    override = os.environ.get("BRVM_PROJECT_ROOT")
    if override:
        root = Path(override).expanduser().resolve()
        if not (root / "pyproject.toml").is_file():
            raise ValueError(
                "BRVM_PROJECT_ROOT doit désigner un projet contenant pyproject.toml."
            )
        return root
    for candidate in Path(__file__).resolve().parents:
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise FileNotFoundError("Racine introuvable ; définir BRVM_PROJECT_ROOT.")


def resolve_path(value: str | Path, root: Path | None = None) -> Path:
    """Résoudre un chemin relatif au projet ; respecter un chemin explicite absolu."""
    path = Path(value).expanduser()
    return (
        path.resolve()
        if path.is_absolute()
        else ((root or project_root()) / path).resolve()
    )
