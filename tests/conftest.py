"""Datos sintéticos con todas las columnas de ATUS (mismos tipos que el parquet procesado)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from cinturon.data import INT_COLS
from cinturon.features import VEHICULOS, VICTIMAS

CATEGORIAS = {
    "COBERTURA": ["Municipal"],
    "ID_ENTIDAD": [f"{i:02d}" for i in range(1, 33)],
    "ID_MUNICIPIO": ["001", "002"],
    "MES": [f"{i:02d}" for i in range(1, 13)],
    "ID_DIA": ["01", "15"],
    "DIASEMANA": ["Domingo", "lunes", "Martes", "Miercoles", "Jueves", "Viernes", "Sabado",
                  "No especificado"],
    "URBANA": ["Sin accidente en esta zona", "Accidente en intersección",
               "Accidente en no intersección"],
    "SUBURBANA": ["Accidente en carretera estatal", "Sin accidente en esta zona",
                  "Accidente en camino rural", "Accidentes en otro camino"],
    "TIPACCID": ["Colisión con vehículo automotor", "Colisión con objeto fijo", "Salida del camino",
                 "Volcadura", "Colisión con peatón (atropellamiento)", "Colisión con animal", "Otro"],
    "CAUSAACCI": ["Conductor", "Peatón o pasajero", "Falla del vehículo",
                  "Mala condición del camino", "Otra"],
    "CAPAROD": ["Pavimentada", "No pavimentada"],
    "SEXO": ["Hombre", "Mujer"],
    "ALIENTO": ["Se ignora", "Sí", "No"],
    "CINTURON": ["Se ignora", "No", "Sí"],
    "CLASACC": ["Sólo daños", "No fatal", "Fatal"],
    "ESTATUS": ["Cifras definitivas"],
}


def datos_sinteticos(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cols = {c: rng.choice(v, n) for c, v in CATEGORIAS.items()}
    cols["ANIO"] = np.full(n, 2023)
    cols["ID_HORA"] = rng.integers(0, 24, n)
    cols["ID_MINUTO"] = rng.integers(0, 60, n)
    cols["ID_EDAD"] = rng.integers(16, 90, n)
    for v in VEHICULOS:
        cols[v] = rng.binomial(1, 0.08, n)
    cols["AUTOMOVIL"] = rng.integers(1, 3, n)
    # El riesgo depende del tipo de accidente y del cinturón, para que los modelos aprendan algo.
    base = np.where(np.isin(cols["TIPACCID"], ["Volcadura", "Salida del camino"]), 0.3, 0.05)
    riesgo = base * np.where(cols["CINTURON"] == "No", 2.0, 1.0)
    cols["CONDHERIDO"] = rng.binomial(1, np.clip(riesgo, 0, 1))
    cols["CONDMUERTO"] = rng.binomial(1, np.clip(riesgo / 3, 0, 1))
    for v in VICTIMAS:
        if v not in cols:
            cols[v] = rng.binomial(1, 0.05, n)
    df = pd.DataFrame(cols)
    for c in INT_COLS:
        df[c] = df[c].astype("Int64")
    for c in df.columns.difference(INT_COLS):
        df[c] = df[c].astype("string")
    return df


@pytest.fixture(scope="session")
def datos() -> pd.DataFrame:
    return datos_sinteticos()
