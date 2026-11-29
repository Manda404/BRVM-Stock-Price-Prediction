"""Configurer une journalisation Loguru unique pour le dashboard et la CLI."""

import logging
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING
from uuid import uuid4
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from loguru import logger

from ..config.io import read_yaml
from ..config.paths import resolve_path

if TYPE_CHECKING:
    from loguru import Record

_LOCK = RLock()
_ACTIVE: "LoggingSettings | None" = None
_SINKS: list[int] = []
_ZONE = ZoneInfo("Africa/Douala")


@dataclass(frozen=True)
class LoggingSettings:
    """Conserver le chemin du journal et les politiques de taille et de rétention."""

    path: Path
    level: str
    rotation: str
    retention: str
    compression: str
    timezone: str
    console: bool
    intercept_standard_logging: bool


def load_logging_settings(path: str | Path | None = None) -> LoggingSettings:
    """Lire et valider les paramètres YAML avant de créer les sorties du logger."""
    document = read_yaml(resolve_path(path or "configs/logging.yaml"))
    fields = {
        "path",
        "level",
        "rotation",
        "retention",
        "compression",
        "timezone",
        "console",
        "intercept_standard_logging",
    }
    if set(document) != fields:
        raise ValueError(f"Champs de logging attendus : {sorted(fields)}.")
    for key in fields - {"console", "intercept_standard_logging"}:
        if not isinstance(document[key], str) or not document[key].strip():
            raise ValueError(
                f"Le paramètre de logging {key} doit être une chaîne non vide."
            )
    for key in ("console", "intercept_standard_logging"):
        if type(document[key]) is not bool:
            raise ValueError(f"{key} doit être un booléen.")
    logger.level(document["level"])
    try:
        ZoneInfo(document["timezone"])
    except ZoneInfoNotFoundError as error:
        raise ValueError("Fuseau horaire du journal inconnu.") from error
    return LoggingSettings(**{**document, "path": resolve_path(document["path"])})


def _local_time(record: "Record") -> None:
    """Formater l'heure de l'événement dans le fuseau choisi sans exposer les variables."""
    record["extra"]["local_time"] = (
        record["time"].astimezone(_ZONE).isoformat(timespec="milliseconds")
    )


class StandardLogIntercept(logging.Handler):
    """Acheminer les messages du logging standard vers les mêmes sorties Loguru."""

    def emit(self, record: logging.LogRecord) -> None:
        """Conserver le niveau et la trace d'exception d'un message standard."""
        try:
            level = logger.level(record.levelname).name
        except ValueError:
            level = record.levelno
        logger.bind(source=record.name).opt(exception=record.exc_info).log(
            level,
            "{}: {}",
            record.name,
            record.getMessage(),
        )


def _intercept_standard_logs(enabled: bool) -> None:
    """Relayer les loggers standard, y compris ceux qui ne propagent pas leurs messages."""
    root = logging.getLogger()
    targets = [root] + [
        value
        for value in root.manager.loggerDict.values()
        if isinstance(value, logging.Logger) and not value.propagate
    ]
    for target in targets:
        for handler in list(target.handlers):
            if isinstance(handler, StandardLogIntercept):
                target.removeHandler(handler)
        if enabled:
            target.addHandler(StandardLogIntercept())
    if enabled:
        root.setLevel(logging.INFO)
    logging.captureWarnings(enabled)


def configure_logging(settings: LoggingSettings | None = None) -> Path:
    """Créer les sorties une seule fois ; réutiliser la configuration lors des reruns."""
    global _ACTIVE, _ZONE
    settings = settings or load_logging_settings()
    with _LOCK:
        if settings == _ACTIVE:
            _intercept_standard_logs(settings.intercept_standard_logging)
            return settings.path
        settings.path.parent.mkdir(parents=True, exist_ok=True)
        for sink in _SINKS:
            logger.remove(sink)
        _SINKS.clear()
        if _ACTIVE is None:
            try:
                logger.remove(0)
            except ValueError:
                pass
        _ZONE = ZoneInfo(settings.timezone)
        logger.configure(extra={"run_id": "-"}, patcher=_local_time)
        template = "{extra[local_time]} | {level: <8} | run={extra[run_id]} | {name}:{function}:{line} | {message}"
        _SINKS.append(
            logger.add(
                settings.path,
                level=settings.level,
                format=template,
                encoding="utf-8",
                rotation=settings.rotation,
                retention=settings.retention,
                compression=settings.compression,
                enqueue=True,
                diagnose=False,
                backtrace=True,
                catch=False,
            )
        )
        if settings.console:
            _SINKS.append(
                logger.add(
                    sys.stderr,
                    level="INFO",
                    format=template,
                    diagnose=False,
                    enqueue=True,
                )
            )
        _intercept_standard_logs(settings.intercept_standard_logging)
        _ACTIVE = settings
        logger.info("Journal applicatif initialisé : {}", settings.path)
        return settings.path


@contextmanager
def experiment_scope() -> Iterator[str]:
    """Associer un identifiant unique aux événements d'une même expérience."""
    run_id = uuid4().hex[:12]
    with logger.contextualize(run_id=run_id):
        yield run_id
