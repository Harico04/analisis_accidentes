"""Datos del dashboard: un parquet ligero por año y un cubo de tendencias.

Uso: ``uv run python -m cinturon.tablero.datos [--verificar-contra artefactos/vN/version.json]``

Lee del ZIP de INEGI los años de ``tablero.years`` (config.yaml), uno a la vez para no cargar todos en
memoria, y aplica la misma limpieza (``data.clean``) y las mismas variables derivadas
(``features.preparar``) que el entrenamiento. Con ``--verificar-contra`` comprueba que los años con los
que se entrenó esa versión del modelo no hayan cambiado; los demás años solo se registran.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import pandas as pd

from cinturon.config import load_config
from cinturon.data import clean, download, extract, sha256, verificar_csv
from cinturon.features import preparar

log = logging.getLogger(__name__)

# Columnas que usa el dashboard (todas las demás se descartan para que la imagen sea ligera).
CATEGORICAS = [
    "ID_ENTIDAD",
    "entidad",
    "TIPACCID",
    "CAUSAACCI",
    "CAPAROD",
    "zona",
    "zona_grupo",
    "SEXO",
    "ALIENTO",
    "CINTURON",
    "grupo_edad",
    "franja_horaria",
    "dia",
    "fin_de_semana",
    "n_vehiculos_cat",
    "MES",
    # Variables agrupadas del modelo de muerte (para comparar crudo vs ajustado).
    "edad_grupo",
    "tipo_grupo",
    "n_vehiculos_grupo",
]
ENTERAS = [
    "lesion_conductor",
    "muerte_conductor",
    "ID_HORA",
    "ID_EDAD",
    "hay_pesado",
    "hay_automovil",
    "hay_camioneta",
    "hay_camion",
    "hay_pascamion",
    "hay_omnibus",
    "hay_microbus",
    "hay_campasaj",
    "hay_tractor",
    "hay_otro_vehiculo",
]
# Dimensiones del cubo de tendencias (todas con pocas categorías).
DIM_TENDENCIAS = [
    "ID_ENTIDAD",
    "TIPACCID",
    "CINTURON",
    "ALIENTO",
    "zona_grupo",
    "SEXO",
    "grupo_edad",
]


def archivo_anio(directorio: Path, anio: int) -> Path:
    return directorio / f"atus_{anio}.parquet"


def ligero(df: pd.DataFrame, anio: int) -> pd.DataFrame:
    """Población del estudio con solo las columnas del dashboard, en tipos compactos."""
    out = df[CATEGORICAS + ENTERAS].copy()
    for c in CATEGORICAS:
        out[c] = out[c].astype("string").fillna("Sin dato").astype("category")
    for c in ENTERAS:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype(
            "Int16" if c in ("ID_HORA", "ID_EDAD") else "int8"
        )
    out.insert(0, "anio", pd.Series(anio, index=out.index, dtype="int16"))
    return out.reset_index(drop=True)


def cubo(df: pd.DataFrame) -> pd.DataFrame:
    """Conteos (n, lesiones, muertes) por año y las dimensiones de tendencias."""
    return (
        df.groupby(["anio", *DIM_TENDENCIAS], observed=True)
        .agg(
            n=("lesion_conductor", "size"),
            lesiones=("lesion_conductor", "sum"),
            muertes=("muerte_conductor", "sum"),
        )
        .reset_index()
    )


def construir(zip_path: Path, anios: list[int], destino: Path) -> tuple[dict[str, str], dict]:
    """Escribe ``atus_<año>.parquet`` y ``tendencias.parquet``; devuelve (hashes, filas por año)."""
    destino.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    filas: dict[str, int] = {}
    cubos = []
    for anio in anios:
        crudo, h = extract(zip_path, [anio])
        hashes |= h
        df = ligero(preparar(clean(crudo)), anio)
        del crudo
        df.to_parquet(archivo_anio(destino, anio), index=False)
        filas[str(anio)] = len(df)
        cubos.append(cubo(df))
        log.info("%d: %d accidentes (población auto)", anio, len(df))
    tendencias = pd.concat(cubos, ignore_index=True)
    for c in DIM_TENDENCIAS:
        tendencias[c] = tendencias[c].astype("string").astype("category")
    tendencias.to_parquet(destino / "tendencias.parquet", index=False)
    return hashes, filas


def verificar(hashes: dict[str, str], esperados: dict[str, str], estricto: bool = True) -> None:
    """Comprueba solo los años del modelo publicado que también están en el dashboard."""
    faltan = sorted(set(esperados) - set(hashes))
    if faltan:
        log.warning("Años del modelo fuera del dashboard, no se verifican: %s", faltan)
    verificar_csv(hashes, {y: h for y, h in esperados.items() if y in hashes}, estricto=estricto)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verificar-contra",
        type=Path,
        metavar="VERSION_JSON",
        help="version.json de una versión publicada del modelo",
    )
    args = parser.parse_args(argv)

    cfg = load_config()
    zip_path = download(cfg)
    hashes, filas = construir(zip_path, cfg.tablero_years, cfg.tablero_dir)
    if args.verificar_contra:
        esperados = json.loads(args.verificar_contra.read_text())["sha256_csv"]
        estricto = os.environ.get("CINTURON_DATOS_ESTRICTO", "1") != "0"
        verificar(hashes, esperados, estricto)
    meta = {
        "fuente": cfg.url,
        "sha256_zip": sha256(zip_path),
        "sha256_csv": hashes,
        "anios": cfg.tablero_years,
        "filas": filas,
    }
    (cfg.tablero_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    log.info("Dashboard: %d años en %s", len(filas), cfg.tablero_dir)


if __name__ == "__main__":
    main()
