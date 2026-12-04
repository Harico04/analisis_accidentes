"""Trabajo de entrenamiento: descarga y limpieza de datos, luego entrenamiento.

Es un paso explícito, separado del servicio: la API y el dashboard usan una versión publicada
(``artefactos/vN``, ver ``cinturon.publicar``), nunca lo que haya en ``models/``.

Si los modelos ya existen y se entrenaron con los mismos datos (mismo SHA-256 del ZIP), no hace
nada. Para rehacerlo todo: ``--forzar`` o ``CINTURON_FORZAR=1``.

Uso: ``uv run python -m cinturon.pipeline [--forzar]``
"""

from __future__ import annotations

import json
import logging
import os
import sys

from cinturon import data, train
from cinturon.config import load_config

log = logging.getLogger(__name__)


def al_dia() -> bool:
    cfg = load_config()
    meta = cfg.processed_path.with_suffix(".json")
    manifest = cfg.models_dir / "manifest.json"
    if not (cfg.processed_path.exists() and meta.exists() and manifest.exists()):
        return False
    sha_datos = json.loads(meta.read_text()).get("sha256")
    sha_modelo = json.loads(manifest.read_text()).get("datos", {}).get("sha256")
    return sha_datos is not None and sha_datos == sha_modelo


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    forzar = "--forzar" in sys.argv or os.environ.get("CINTURON_FORZAR") == "1"
    if not forzar and al_dia():
        log.info("Datos y modelos al día; nada que hacer (usa --forzar para rehacer)")
        return
    data.main([])
    train.main()


if __name__ == "__main__":
    main()
