"""Promoción de un entrenamiento a versión publicada del modelo.

Copia ``models/`` y ``reports/`` a ``artefactos/<version>/`` junto con ``version.json`` (de dónde
salió: datos, código, librerías) y ``SHA256SUMS``. Los datos **no** se copian: siempre se obtienen
de INEGI con ``cinturon.data``; ``version.json`` guarda solo su huella (SHA-256 de cada CSV).

La API y el dashboard se construyen con una versión publicada fija (``MODELO_VERSION``); la
construcción de la imagen ejecuta ``--verificar`` y falla si algún archivo no coincide.

Uso:
    uv run python -m cinturon.publicar v2 [--forzar]
    uv run python -m cinturon.publicar --verificar artefactos/v2
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

from cinturon.config import ROOT, Config, load_config
from cinturon.data import sha256

log = logging.getLogger(__name__)

SUMAS = "SHA256SUMS"
VERSION = "version.json"


class ArtefactoInvalido(RuntimeError):
    """Falta un archivo de la versión publicada o su contenido cambió."""


def _git(*args: str) -> str | None:
    try:
        r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return r.stdout.strip()


def _escribir_sumas(directorio: Path) -> None:
    archivos = sorted(p for p in directorio.rglob("*") if p.is_file() and p.name != SUMAS)
    lineas = [f"{sha256(p)}  {p.relative_to(directorio).as_posix()}" for p in archivos]
    (directorio / SUMAS).write_text("\n".join(lineas) + "\n", encoding="utf-8")


def verificar(directorio: Path) -> dict:
    """Comprueba SHA256SUMS y que estén los modelos del manifiesto. Devuelve version.json."""
    directorio = Path(directorio)
    sumas = directorio / SUMAS
    if not sumas.exists():
        raise ArtefactoInvalido(f"No existe {sumas}")
    esperados = {}
    for linea in sumas.read_text(encoding="utf-8").splitlines():
        if linea.strip():
            h, ruta = linea.split(maxsplit=1)
            esperados[ruta] = h
    for ruta, h in esperados.items():
        p = directorio / ruta
        if not p.is_file():
            raise ArtefactoInvalido(f"Falta {ruta}")
        if sha256(p) != h:
            raise ArtefactoInvalido(f"{ruta} no coincide con su SHA-256")
    for requerido in [VERSION, "modelos/manifest.json"]:
        if requerido not in esperados:
            raise ArtefactoInvalido(f"{requerido} no está en {SUMAS}")
    manifest = json.loads((directorio / "modelos/manifest.json").read_text(encoding="utf-8"))
    for info in manifest["modelos"].values():
        if f"modelos/{info['archivo']}" not in esperados:
            raise ArtefactoInvalido(f"Falta el modelo {info['archivo']}")
    return json.loads((directorio / VERSION).read_text(encoding="utf-8"))


def publicar(version: str, cfg: Config, destino: Path | None = None, forzar: bool = False) -> Path:
    destino = (destino or ROOT / "artefactos") / version
    manifest_path = cfg.models_dir / "manifest.json"
    meta_path = cfg.processed_path.with_suffix(".json")
    if not manifest_path.exists():
        raise FileNotFoundError("No hay modelos entrenados: ejecuta cinturon.pipeline primero")
    if not meta_path.exists():
        raise FileNotFoundError(f"No existe {meta_path}: ejecuta cinturon.data primero")
    meta = json.loads(meta_path.read_text())
    manifest = json.loads(manifest_path.read_text())
    if "sha256_csv" not in meta:
        raise ValueError(f"{meta_path} no tiene sha256_csv: vuelve a ejecutar cinturon.data")
    if manifest.get("datos", {}).get("sha256") != meta["sha256"]:
        raise ValueError("Los modelos se entrenaron con otros datos: vuelve a entrenar")
    if destino.exists():
        if not forzar:
            raise FileExistsError(f"{destino} ya existe (usa --forzar para reemplazarla)")
        shutil.rmtree(destino)

    shutil.copytree(cfg.models_dir, destino / "modelos")
    shutil.copytree(cfg.reports_dir, destino / "reportes")
    manifest["version"] = version
    (destino / "modelos/manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    info = {
        "version": version,
        "publicado": datetime.now(UTC).isoformat(timespec="seconds"),
        "entrenado": manifest.get("entrenado"),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_cambios_sin_commit": bool(_git("status", "--porcelain")),
        "datos": {
            "fuente": meta["source"],
            "anios": meta["years"],
            "filas": meta["rows"],
            "sha256_zip": meta["sha256"],
        },
        "sha256_csv": meta["sha256_csv"],
        "sklearn": manifest.get("sklearn"),
        "servidos": manifest["servidos"],
    }
    (destino / VERSION).write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    _escribir_sumas(destino)
    verificar(destino)
    log.info("Publicada %s en %s", version, destino)
    return destino


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("version", nargs="?", help="nombre de la versión, p. ej. v2")
    parser.add_argument("--forzar", action="store_true", help="reemplaza una versión existente")
    parser.add_argument("--verificar", type=Path, metavar="DIR",
                        help="solo comprueba una versión publicada")
    args = parser.parse_args(argv)
    if args.verificar:
        info = verificar(args.verificar)
        log.info("Versión %s íntegra", info["version"])
        return
    if not args.version:
        parser.error("indica la versión a publicar o --verificar DIR")
    publicar(args.version, load_config(), forzar=args.forzar)


if __name__ == "__main__":
    main()
