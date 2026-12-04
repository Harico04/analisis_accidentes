"""Agregaciones del dashboard: tasas con IC de Wilson, por año, entidad y factor.

Funciones puras (sin Dash) para poder probarlas con datos sintéticos.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from cinturon.config import ROOT, load_config
from cinturon.features import ENTIDADES, ESTADOS_BUEN_REGISTRO, REFERENCIAS
from cinturon.stats import mantel_haenszel_or, odds_ratio_2x2, wilson

OBJETIVOS = {"lesion_conductor": "lesiones", "muerte_conductor": "muertes"}
ORDEN = {
    "CINTURON": ["Sí", "No", "Se ignora"],
    "ALIENTO": ["No", "Sí", "Se ignora"],
    "SEXO": ["Hombre", "Mujer"],
    "grupo_edad": ["12-17", "18-24", "25-34", "35-44", "45-54", "55-64", "65+", "Sin dato"],
    "franja_horaria": [
        "Madrugada (0-5)",
        "Mañana (6-11)",
        "Tarde (12-17)",
        "Noche (18-23)",
        "Sin dato",
    ],
    "dia": ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"],
    "n_vehiculos_cat": ["0", "1 (solo)", "2", "3", "4+"],
    "zona_grupo": ["Urbana", "Carretera estatal", "Camino rural u otro"],
}
VEHICULOS = {
    "hay_automovil": "Automóvil",
    "hay_camioneta": "Camioneta",
    "hay_camion": "Camión de carga",
    "hay_pascamion": "Camión de pasajeros",
    "hay_omnibus": "Ómnibus",
    "hay_microbus": "Microbús",
    "hay_campasaj": "Camioneta de pasajeros",
    "hay_tractor": "Tractor",
    "hay_otro_vehiculo": "Otro (tren, tranvía…)",
}
MIN_N = 200  # por debajo, la tasa se muestra atenuada ("pocos casos")
MIN_REGISTRADOS = 500  # registros Sí/No mínimos para mostrar el cinturón de un año


# --- Carga -----------------------------------------------------------------------------------
def _dir_tablero() -> Path:
    if os.environ.get("CINTURON_TABLERO_DIR"):
        return Path(os.environ["CINTURON_TABLERO_DIR"])
    return load_config().tablero_dir


def anios_disponibles(directorio: Path | None = None) -> list[int]:
    d = directorio or _dir_tablero()
    return sorted(int(p.stem.split("_")[1]) for p in d.glob("atus_*.parquet"))


@lru_cache(maxsize=4)
def cargar_anio(anio: int, directorio: Path | None = None) -> pd.DataFrame:
    return pd.read_parquet((directorio or _dir_tablero()) / f"atus_{anio}.parquet")


@lru_cache(maxsize=1)
def cargar_tendencias(directorio: Path | None = None) -> pd.DataFrame:
    return pd.read_parquet((directorio or _dir_tablero()) / "tendencias.parquet")


def dir_reportes() -> Path | None:
    """Reportes del modelo publicado: reports/ o, si no existe, artefactos/<versión>/reportes."""
    cfg = load_config()
    version = os.environ.get("MODELO_VERSION", "v1")
    for d in (cfg.reports_dir, ROOT / "artefactos" / version / "reportes"):
        if (d / "odds_ratios.csv").exists():
            return d
    return None


@lru_cache(maxsize=1)
def cargar_reportes() -> dict:
    d = dir_reportes()
    if d is None:
        return {}
    out = {"dir": d}
    for nombre in ("odds_ratios", "sensibilidad_cinturon", "importancia_permutacion"):
        p = d / f"{nombre}.csv"
        if p.exists():
            out[nombre] = pd.read_csv(p)
    p = d / "metricas.json"
    if p.exists():
        out["metricas"] = json.loads(p.read_text())
    return out


# --- Filtros ---------------------------------------------------------------------------------
def filtrar(
    df: pd.DataFrame,
    entidades: list[str] | None = None,
    zona: str | None = None,
    sexo: str | None = None,
) -> pd.DataFrame:
    """Filtros globales; `entidades` son claves "01".."32". Vacío o None = sin filtro."""
    m = np.ones(len(df), dtype=bool)
    if entidades:
        m &= df["ID_ENTIDAD"].isin(entidades).to_numpy()
    if zona:
        m &= (df["zona_grupo"] == zona).to_numpy()
    if sexo:
        m &= (df["SEXO"] == sexo).to_numpy()
    return df[m]


# --- Tasas -----------------------------------------------------------------------------------
def _con_ic(g: pd.DataFrame) -> pd.DataFrame:
    n = g["n"].to_numpy(dtype=float)
    ev = g["eventos"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p, li, ls = wilson(ev, n)
    return g.assign(tasa=p, li=li, ls=ls, pocos=g["n"] < MIN_N)


def tasa_global(df: pd.DataFrame, y: str) -> dict:
    n, ev = len(df), int(df[y].sum()) if len(df) else 0
    if n == 0:
        return {"n": 0, "eventos": 0, "tasa": np.nan, "li": np.nan, "ls": np.nan}
    p, li, ls = wilson(ev, n)
    return {"n": n, "eventos": ev, "tasa": float(p), "li": float(li), "ls": float(ls)}


def tasas(df: pd.DataFrame, por: str | list[str], y: str, orden: bool = True) -> pd.DataFrame:
    """n, eventos, tasa y su IC 95 % (Wilson) por categoría de `por`."""
    cols = [por] if isinstance(por, str) else list(por)
    g = df.groupby(cols, observed=True)[y].agg(n="size", eventos="sum").reset_index()
    g[cols] = g[cols].astype(str)
    g = _con_ic(g)
    if orden and len(cols) == 1 and cols[0] in ORDEN:
        niveles = [x for x in ORDEN[cols[0]] if x in set(g[cols[0]])]
        g = g.set_index(cols[0]).loc[niveles].reset_index()
    return g


def tasas_vehiculo(df: pd.DataFrame, y: str) -> pd.DataFrame:
    """Tasa de los accidentes en que participa cada tipo de vehículo (no excluyentes)."""
    filas = []
    for col, nombre in VEHICULOS.items():
        sub = df[df[col] > 0]
        if len(sub):
            filas.append({"vehiculo": nombre, "n": len(sub), "eventos": int(sub[y].sum())})
    return (
        _con_ic(pd.DataFrame(filas))
        if filas
        else pd.DataFrame(columns=["vehiculo", "n", "eventos", "tasa", "li", "ls", "pocos"])
    )


def por_entidad(df: pd.DataFrame, y: str) -> pd.DataFrame:
    """Tasa por entidad + porcentaje de cinturón "Se ignora"; incluye las 32 claves."""
    g = tasas(df, "ID_ENTIDAD", y, orden=False)
    ign = (
        df.assign(_ign=df["CINTURON"] == "Se ignora")
        .groupby("ID_ENTIDAD", observed=True)["_ign"]
        .mean()
    )
    ign.index = ign.index.astype(str)
    base = pd.DataFrame({"ID_ENTIDAD": list(ENTIDADES)})
    g = base.merge(g, on="ID_ENTIDAD", how="left")
    g["entidad"] = g["ID_ENTIDAD"].map(ENTIDADES)
    g["pct_ignora"] = g["ID_ENTIDAD"].map(ign)
    g["n"] = g["n"].fillna(0).astype(int)
    g["eventos"] = g["eventos"].fillna(0).astype(int)
    return g


def kpis(df: pd.DataFrame) -> dict:
    reg = df["CINTURON"].isin(["Sí", "No"])
    return {
        "n": len(df),
        "lesion": tasa_global(df, "lesion_conductor"),
        "muerte": tasa_global(df, "muerte_conductor"),
        "pct_cinturon_registrado": float(reg.mean()) if len(df) else np.nan,
        "n_cinturon_registrado": int(reg.sum()),
    }


# --- Cinturón (faltantes no aleatorios) ------------------------------------------------------
def cinturon_registrado_suficiente(df: pd.DataFrame) -> bool:
    return int(df["CINTURON"].isin(["Sí", "No"]).sum()) >= MIN_REGISTRADOS


def ignora_por_desenlace(df: pd.DataFrame) -> pd.DataFrame:
    """% de cinturón "Se ignora" para conductores ilesos, lesionados y muertos."""
    des = np.select(
        [df["muerte_conductor"] == 1, df["lesion_conductor"] == 1],
        ["Muerto", "Lesionado (no muerto)"],
        "Ileso",
    )
    t = df.assign(desenlace=des, ign=df["CINTURON"] == "Se ignora")
    g = t.groupby("desenlace")["ign"].agg(n="size", eventos="sum").reset_index()
    g = _con_ic(g)
    orden = [x for x in ["Ileso", "Lesionado (no muerto)", "Muerto"] if x in set(g["desenlace"])]
    return g.set_index("desenlace").loc[orden].reset_index()


def or_cinturon(df: pd.DataFrame, y: str) -> pd.DataFrame:
    """OR de No vs Sí: crudo, MH por entidad, y por cada estado con buen registro."""
    reg = df[df["CINTURON"].isin(["Sí", "No"])]
    filas = []
    if len(reg) and reg[y].sum() > 0:
        expuesto = reg["CINTURON"].eq("No")
        a = float((expuesto & reg[y].eq(1)).sum())
        b = float((expuesto & reg[y].eq(0)).sum())
        c = float((~expuesto & reg[y].eq(1)).sum())
        d = float((~expuesto & reg[y].eq(0)).sum())
        filas.append(
            {"estimacion": "Crudo (registrados)", "grupo": "Nacional"}
            | odds_ratio_2x2(a, b, c, d)
            | {"n": len(reg), "eventos": int(a + c)}
        )
        mh = mantel_haenszel_or(reg, expuesto, y, "ID_ENTIDAD")
        if np.isfinite(mh["or"]):
            filas.append(
                {
                    "estimacion": "Mantel-Haenszel por entidad",
                    "grupo": "Nacional",
                    "or": mh["or"],
                    "li": mh["li"],
                    "ls": mh["ls"],
                    "n": mh.get("n", len(reg)),
                    "eventos": mh.get("eventos", 0),
                }
            )
    for clave in ESTADOS_BUEN_REGISTRO:
        sub = reg[reg["ID_ENTIDAD"] == clave]
        if len(sub) < 50 or sub[y].sum() == 0:
            continue
        e = sub["CINTURON"].eq("No")
        a = float((e & sub[y].eq(1)).sum())
        b = float((e & sub[y].eq(0)).sum())
        c = float((~e & sub[y].eq(1)).sum())
        d = float((~e & sub[y].eq(0)).sum())
        filas.append(
            {"estimacion": ENTIDADES[clave], "grupo": "Estado con buen registro"}
            | odds_ratio_2x2(a, b, c, d)
            | {"n": len(sub), "eventos": int(a + c)}
        )
    return pd.DataFrame(filas)


# --- Tendencias ------------------------------------------------------------------------------
def tendencia(
    cubo: pd.DataFrame,
    y: str,
    por: str | None = None,
    entidades: list[str] | None = None,
    zona: str | None = None,
    sexo: str | None = None,
) -> pd.DataFrame:
    """Tasa por año (y por `por`, si se da) desde el cubo de tendencias."""
    c = filtrar(cubo, entidades, zona, sexo)
    eventos = OBJETIVOS[y]
    cols = ["anio"] + ([por] if por else [])
    g = c.groupby(cols, observed=True)[["n", eventos]].sum().reset_index()
    g = g.rename(columns={eventos: "eventos"})
    if por:
        g[por] = g[por].astype(str)
    g = g[g["n"] > 0]
    if por in ORDEN:
        rango = {v: i for i, v in enumerate(ORDEN[por])}
        g = g.sort_values([por, "anio"], key=lambda c: c.map(rango) if c.name == por else c)
    return _con_ic(g)


def tendencia_ignora(
    cubo: pd.DataFrame,
    entidades: list[str] | None = None,
    zona: str | None = None,
    sexo: str | None = None,
) -> pd.DataFrame:
    """% de cinturón "Se ignora" por año."""
    c = filtrar(cubo, entidades, zona, sexo)
    t = c.assign(ign=np.where(c["CINTURON"] == "Se ignora", c["n"], 0))
    g = t.groupby("anio")[["n", "ign"]].sum().reset_index().rename(columns={"ign": "eventos"})
    return _con_ic(g)


# --- Crudo vs ajustado por el modelo ---------------------------------------------------------
NO_COMPARABLES = ("entidad", "mes")
# Último año con el que se entrenó el modelo (config.yaml data.years).
ANIO_MODELO = load_config().years[-1]  # efectos fijos del modelo, no factores de riesgo


def _nivel(termino: str) -> str:
    return termino[termino.index("[") + 1 : -1] if termino.endswith("]") else termino


def referencia(df: pd.DataFrame, variable: str) -> str | None:
    """Categoría de referencia del modelo: la de REFERENCIAS o, si no está, la más frecuente."""
    if variable not in df.columns or variable.startswith("hay_"):
        return None
    ref = REFERENCIAS.get(variable)
    valores = df[variable].astype(str)
    return ref if ref in set(valores) else valores.mode().iloc[0]


def or_crudo_niveles(df: pd.DataFrame, variable: str, y: str, niveles: list[str]) -> pd.DataFrame:
    """OR crudo de cada nivel frente a la referencia (o de 1 vs 0 en los indicadores ``hay_*``)."""
    filas = []
    o = df[y].astype(bool).to_numpy()
    if variable.startswith("hay_"):
        grupos = {variable: (df[variable] > 0).to_numpy()}
        base = ~grupos[variable]
    else:
        valores = df[variable].astype(str).to_numpy()
        base = valores == referencia(df, variable)
        grupos = {n: valores == n for n in niveles}
    for nivel, e in grupos.items():
        a, b = float((e & o).sum()), float((e & ~o).sum())
        c, d = float((base & o).sum()), float((base & ~o).sum())
        if a + b == 0 or c + d == 0:
            filas.append(
                {
                    "nivel": nivel,
                    "or_crudo": np.nan,
                    "li_crudo": np.nan,
                    "ls_crudo": np.nan,
                    "n": int(a + b),
                }
            )
            continue
        r = odds_ratio_2x2(a, b, c, d)
        filas.append(
            {
                "nivel": nivel,
                "or_crudo": r["or"],
                "li_crudo": r["li"],
                "ls_crudo": r["ls"],
                "n": int(a + b),
            }
        )
    return pd.DataFrame(filas, columns=["nivel", "or_crudo", "li_crudo", "ls_crudo", "n"])


def crudo_vs_ajustado(df: pd.DataFrame, ors: pd.DataFrame, variable: str, y: str) -> pd.DataFrame:
    """Una fila por nivel del modelo A: OR ajustado (del reporte) y OR crudo (de `df`).

    Los niveles "Otros (agrupados)" no tienen equivalente crudo directo y quedan sin OR crudo.
    """
    sub = ors[(ors["objetivo"] == y) & (ors["modelo"] == "A") & (ors["variable"] == variable)]
    if sub.empty or variable not in df.columns:
        return pd.DataFrame()
    aj = sub.assign(nivel=sub["termino"].map(_nivel)).rename(
        columns={"or": "or_aj", "li": "li_aj", "ls": "ls_aj"}
    )[["nivel", "or_aj", "li_aj", "ls_aj", "p"]]
    cr = or_crudo_niveles(df, variable, y, list(aj["nivel"]))
    out = aj.merge(cr, on="nivel", how="left")
    return out.assign(variable=variable, referencia=referencia(df, variable))


def factores_clave(
    df: pd.DataFrame, ors: pd.DataFrame, y: str, n_riesgo: int = 6, n_protector: int = 4
) -> pd.DataFrame:
    """Niveles con efecto ajustado claro (IC excluye 1): los que más suben y más bajan el riesgo."""
    variables = [
        v
        for v in ors[(ors["objetivo"] == y) & (ors["modelo"] == "A")]["variable"].unique()
        if v not in NO_COMPARABLES
    ]
    todo = pd.concat([crudo_vs_ajustado(df, ors, v, y) for v in variables], ignore_index=True)
    if todo.empty:
        return todo
    claro = todo[
        ((todo["li_aj"] > 1) | (todo["ls_aj"] < 1)) & ~todo["nivel"].str.startswith("Otros")
    ]
    # "Sin dato" y "Se ignora" describen el registro, no el riesgo.
    claro = claro[~claro["nivel"].isin(["Sin dato", "Se ignora"])]
    riesgo = claro[claro["or_aj"] > 1].nlargest(n_riesgo, "or_aj")
    protector = claro[claro["or_aj"] < 1].nsmallest(n_protector, "or_aj")
    return pd.concat([riesgo, protector], ignore_index=True)
