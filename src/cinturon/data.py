"""Descarga, extracción y limpieza de los datos abiertos ATUS de INEGI.

Uso: ``uv run python -m cinturon.data``
"""

from __future__ import annotations

import hashlib
import json
import logging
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


def extract(zip_path: Path, years: list[int]) -> pd.DataFrame:
    """Lee únicamente los CSV de los años pedidos directamente desde el ZIP."""
    frames = []
    with zipfile.ZipFile(zip_path) as zf:
        names = set(zf.namelist())
        for year in years:
            member = f"conjunto_de_datos/atus_anual_{year}.csv"
            if member not in names:
                raise FileNotFoundError(f"{member} no está en {zip_path.name}")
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
    return pd.concat(frames, ignore_index=True)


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


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    zip_path = download(cfg)
    digest = sha256(zip_path)
    log.info("SHA-256 %s", digest)
    df = clean(extract(zip_path, cfg.years))
    cfg.processed_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(cfg.processed_path, index=False)
    meta = {"source": cfg.url, "sha256": digest, "years": cfg.years, "rows": len(df)}
    cfg.processed_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
    log.info("Guardado %s (%d filas)", cfg.processed_path, len(df))


if __name__ == "__main__":
    main()
