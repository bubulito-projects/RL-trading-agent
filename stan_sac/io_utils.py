"""Lecture / écriture de fichiers partagés entre le process d'entraînement et l'app.

- Écritures JSON ATOMIQUES : on écrit dans un fichier temporaire puis ``os.replace``.
  Sous Windows, ``os.replace`` échoue (PermissionError) si un autre process a le
  fichier cible ouvert au même instant (l'app qui lit status.json, OneDrive, un
  antivirus...) : on réessaie quelques fois.
- Lectures TOLÉRANTES : fichier absent, verrouillé ou à moitié écrit -> ``None``
  (JSON) ou dernière ligne ignorée (JSONL).
- Toutes les valeurs sont converties en types JSON standards (numpy -> Python,
  NaN / inf -> null) pour que les fichiers soient du JSON strictement valide.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any

_TMP_COUNTER = 0
_TMP_LOCK = threading.Lock()


# ---------------------------------------------------------------------------
# Dates
# ---------------------------------------------------------------------------
def now_iso() -> str:
    """Date/heure locale ISO 8601 avec fuseau, ex. '2026-12-04T16:30:12+01:00'."""
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def parse_iso(value: Any) -> _dt.datetime | None:
    """ISO 8601 -> datetime avec fuseau (None si invalide)."""
    if not value or not isinstance(value, str):
        return None
    try:
        d = _dt.datetime.fromisoformat(value)
    except ValueError:
        return None
    if d.tzinfo is None:
        d = d.astimezone()  # heure locale naïve -> heure locale avec fuseau
    return d


def seconds_since(value: Any) -> float | None:
    """Nombre de secondes écoulées depuis une date ISO (None si invalide)."""
    d = parse_iso(value)
    if d is None:
        return None
    return (_dt.datetime.now(_dt.timezone.utc) - d).total_seconds()


# ---------------------------------------------------------------------------
# Conversion en JSON strict
# ---------------------------------------------------------------------------
def to_jsonable(obj: Any) -> Any:
    """Convertit récursivement en types JSON (numpy, pandas, Path, NaN -> None...)."""
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, int):
        return int(obj)
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (_dt.datetime, _dt.date)):
        return obj.isoformat()
    # numpy / pandas sans les importer (ce module doit rester léger)
    item = getattr(obj, "item", None)
    if callable(item):
        try:
            return to_jsonable(obj.item())  # scalaire numpy
        except (ValueError, TypeError):
            pass
    tolist = getattr(obj, "tolist", None)
    if callable(tolist):
        return to_jsonable(obj.tolist())  # tableau numpy
    isoformat = getattr(obj, "isoformat", None)
    if callable(isoformat):
        return obj.isoformat()  # pandas.Timestamp
    return str(obj)


def dumps(obj: Any, indent: int | None = None) -> str:
    return json.dumps(to_jsonable(obj), ensure_ascii=False, allow_nan=False, indent=indent)


# ---------------------------------------------------------------------------
# Écritures
# ---------------------------------------------------------------------------
def _tmp_path(path: Path) -> Path:
    global _TMP_COUNTER
    with _TMP_LOCK:
        _TMP_COUNTER += 1
        n = _TMP_COUNTER
    return path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.{n}.tmp")


def atomic_write_text(path, text: str, retries: int = 50, delay: float = 0.05) -> None:
    """Écrit `text` dans `path` de façon atomique (tmp + os.replace), avec réessais."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path(path)
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    last_err: Exception | None = None
    for _ in range(retries):
        try:
            os.replace(tmp, path)
            return
        except PermissionError as e:  # fichier cible ouvert par un lecteur (Windows)
            last_err = e
            time.sleep(delay)
    try:
        os.remove(tmp)
    except OSError:
        pass
    raise last_err if last_err else OSError(f"Écriture impossible : {path}")


def atomic_write_json(path, obj: Any, indent: int | None = None, **kw) -> None:
    atomic_write_text(path, dumps(obj, indent=indent), **kw)


def append_jsonl(path, obj: Any, retries: int = 20, delay: float = 0.05) -> None:
    """Ajoute une ligne JSON (avec son '\\n') à la fin de `path`."""
    path = Path(path)
    line = dumps(obj) + "\n"
    last_err: Exception | None = None
    for _ in range(retries):
        try:
            with open(path, "a", encoding="utf-8", newline="\n") as f:
                f.write(line)
            return
        except PermissionError as e:
            last_err = e
            time.sleep(delay)
    raise last_err if last_err else OSError(f"Écriture impossible : {path}")


# ---------------------------------------------------------------------------
# Lectures tolérantes
# ---------------------------------------------------------------------------
def read_json(path, retries: int = 3, delay: float = 0.05) -> Any:
    """Contenu d'un fichier JSON, ou None s'il est absent, verrouillé ou incomplet."""
    path = Path(path)
    for attempt in range(retries):
        try:
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            return None
        except (PermissionError, json.JSONDecodeError, UnicodeDecodeError, OSError):
            if attempt < retries - 1:
                time.sleep(delay)
    return None


def read_jsonl(path) -> list[dict]:
    """Lignes d'un fichier JSONL. Ignore une dernière ligne incomplète (en cours
    d'écriture) et les lignes illisibles. Fichier absent -> liste vide."""
    path = Path(path)
    data = None
    for attempt in range(3):
        try:
            with open(path, "rb") as f:
                data = f.read()
            break
        except FileNotFoundError:
            return []
        except (PermissionError, OSError):
            time.sleep(0.05)
    if not data:
        return []
    text = data.decode("utf-8", errors="replace")
    lines = text.split("\n")
    if not text.endswith("\n"):
        lines = lines[:-1]  # dernière ligne pas encore terminée
    out = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return out
