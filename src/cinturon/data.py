"""Descarga, extracción y limpieza de los datos abiertos ATUS de INEGI.

Uso: ``uv run python -m cinturon.data [--verificar-contra artefactos/vN/version.json]``

Con ``--verificar-contra`` se comprueba que el CSV de cada año sea el mismo con el que se entrenó
esa versión del modelo. Si INEGI lo revisó, falla (o solo avisa si ``CINTURON_DATOS_ESTRICTO=0``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import zipfile
from pathlib import Path

import pandas as pd
import requests

from cinturon.config import Config, load_config

log = logging.getLogger(__name__)

ZIP_NAME = "atus_anual_csv.zip"
DICT_MEMBER = "diccionario_de_datos/diccionario_de_datos_atus_anual_1997_2023.csv"
SIN_DATO = "Certificado cero"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(cfg: Config, force: bool = False) -> Path:
    """Descarga el ZIP de ATUS (todos los años) si no existe localmente."""
    cfg.raw_dir.mkdir(parents=True, exist_ok=True)
    dest = cfg.raw_dir / ZIP_NAME
    if dest.exists() and not force and zipfile.is_zipfile(dest):
        log.info("ZIP ya presente: %s", dest)
        return dest
    log.info("Descargando %s", cfg.url)
    tmp = dest.with_suffix(".part")
    # INEGI sirve el ZIP con Content-Type text/html: se valida por contenido, no por cabecera.
    with requests.get(cfg.url, stream=True, timeout=60, headers={"User-Agent": "Mozilla/5.0"}) as r:
        r.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1 << 20):
                f.write(chunk)
    with tmp.open("rb") as f:
        if f.read(2) != b"PK":
            tmp.unlink()
            raise RuntimeError("La descarga no es un archivo ZIP válido")
    tmp.replace(dest)
    return dest


class DatosDistintos(RuntimeError):
    """El CSV descargado no es el mismo con el que se entrenó la versión publicada."""


def extract(zip_path: Path, years: list[int]) -> tuple[pd.DataFrame, dict[str, str]]:
    """Lee únicamente los CSV de los años pedidos directamente desde el ZIP.

    Devuelve también el SHA-256 de cada CSV: a diferencia del ZIP completo, no cambia cuando
    INEGI agrega un año nuevo al archivo.
    """
    frames = []
    hashes: dict[str, str] = {}
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        for year in years:
            member = f"conjunto_de_datos/atus_anual_{year}.csv"
            if member not in names:
                raise FileNotFoundError(f"{member} no está en {zip_path.name}")
            h = hashlib.sha256()
            with zf.open(member) as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
            hashes[str(year)] = h.hexdigest()
            with zf.open(member) as f:
                frames.append(
                    pd.read_csv(
                        # Las filas terminan en coma: index_col=False evita desplazar columnas.
                        f,
                        encoding="utf-8-sig",
                        dtype=str,
                        index_col=False,
                        low_memory=False,
                    )
                )
        if DICT_MEMBER in names:
            out = zip_path.parent / Path(DICT_MEMBER).name
            # El diccionario viene en UTF-8 (posible BOM); se guarda en UTF-8 sin BOM.
            out.write_text(zf.read(DICT_MEMBER).decode("utf-8-sig"), encoding="utf-8")
    log.info("Leídos %d años", len(frames))
    return pd.concat(frames, ignore_index=True), hashes


INT_COLS = [
    "ANIO",
    "ID_HORA",
    "ID_MINUTO",
    "ID_EDAD",
    "AUTOMOVIL",
    "CAMPASAJ",
    "MICROBUS",
    "PASCAMION",
    "OMNIBUS",
    "TRANVIA",
    "CAMIONETA",
    "CAMION",
    "TRACTOR",
    "FERROCARRI",
    "MOTOCICLET",
    "BICICLETA",
    "OTROVEHIC",
    "CONDMUERTO",
    "CONDHERIDO",
    "PASAMUERTO",
    "PASAHERIDO",
    "PEATMUERTO",
    "PEATHERIDO",
    "CICLMUERTO",
    "CICLHERIDO",
    "OTROMUERTO",
    "OTROHERIDO",
    "NEMUERTO",
    "NEHERIDO",
]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip() for c in df.columns]
    df = df.loc[:, [c for c in df.columns if c and not c.startswith("Unnamed")]]
    for c in df.columns.difference(INT_COLS):
        df[c] = df[c].astype("string").str.strip()
    for c in INT_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")

    # Homogeneizar mayúsculas ("Sólo daños" vs "Sólo Daños", "Cifras Revisadas"...).
    df["CLASACC"] = df["CLASACC"].str.capitalize()
    df["CAPAROD"] = df["CAPAROD"].str.capitalize()

    # Códigos especiales -> faltante.
    df["ID_EDAD"] = df["ID_EDAD"].mask(df["ID_EDAD"].isin([0, 99]))
    df["ID_HORA"] = df["ID_HORA"].mask(df["ID_HORA"] == 99)

    n0 = len(df)
    df = df[df["TIPACCID"] != SIN_DATO]  # registros sin accidentes
    df = df[df["SEXO"] != "Se fugó"]  # sin información del conductor
    log.info("Filas: %d -> %d tras limpieza", n0, len(df))
    return df.reset_index(drop=True)


def verificar_csv(obtenidos: dict[str, str], esperados: dict[str, str], estricto: bool = True) -> None:
    """Compara el SHA-256 de cada CSV con el registrado en una versión publicada del modelo."""
    distintos = sorted(y for y, h in esperados.items() if obtenidos.get(y) != h)
    if not distintos:
        log.info("Datos idénticos a los de la versión publicada (%s)", ", ".join(sorted(esperados)))
        return
    msg = (
        f"INEGI revisó los datos de {', '.join(distintos)}: no son los mismos con los que se entrenó "
        "la versión publicada. Vuelve a entrenar y publica una versión nueva "
        "(o usa DATOS_ESTRICTO=0 para continuar solo con un aviso)."
    )
    if estricto:
        raise DatosDistintos(msg)
    log.warning(msg)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verificar-contra", type=Path, metavar="VERSION_JSON",
                        help="version.json de una versión publicada del modelo")
    args = parser.parse_args(argv)

    cfg = load_config()
    zip_path = download(cfg)
    digest = sha256(zip_path)
    log.info("SHA-256 %s", digest)
    datos, hashes = extract(zip_path, cfg.years)
    if args.verificar_contra:
        esperados = json.loads(args.verificar_contra.read_text())["sha256_csv"]
        estricto = os.environ.get("CINTURON_DATOS_ESTRICTO", "1") != "0"
        verificar_csv(hashes, esperados, estricto=estricto)
    df = clean(datos)
    cfg.processed_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cfg.processed_path, index=False)
    meta = {"source": cfg.url, "sha256": digest, "sha256_csv": hashes, "years": cfg.years,
            "rows": len(df)}
    cfg.processed_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    log.info("Guardado %s (%d filas)", cfg.processed_path, len(df))


if __name__ == "__main__":
    main()
