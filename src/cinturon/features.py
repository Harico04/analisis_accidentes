"""Objetivos, población de estudio y variables derivadas.

Una sola implementación para el cuaderno, el entrenamiento y la API, de modo que las tres partes
transforman los registros igual.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

VEHICULOS = [
    "AUTOMOVIL", "CAMPASAJ", "MICROBUS", "PASCAMION", "OMNIBUS", "TRANVIA", "CAMIONETA",
    "CAMION", "TRACTOR", "FERROCARRI", "MOTOCICLET", "BICICLETA", "OTROVEHIC",
]
VICTIMAS = [
    "CONDMUERTO", "CONDHERIDO", "PASAMUERTO", "PASAHERIDO", "PEATMUERTO", "PEATHERIDO",
    "CICLMUERTO", "CICLHERIDO", "OTROMUERTO", "OTROHERIDO", "NEMUERTO", "NEHERIDO",
]
# Consecuencias del accidente medidas junto con el objetivo: nunca son variables explicativas.
FUGA = VICTIMAS + ["CLASACC"]
PREFIJOS_FUGA = ("COND", "PASA", "PEAT", "CICL", "OTROMUERTO", "OTROHERIDO", "NE")
CONSTANTES = ["ANIO", "ESTATUS", "COBERTURA"]
OBJETIVOS = ["lesion_conductor", "muerte_conductor"]

ENTIDADES = {
    "01": "Aguascalientes", "02": "Baja California", "03": "Baja California Sur", "04": "Campeche",
    "05": "Coahuila", "06": "Colima", "07": "Chiapas", "08": "Chihuahua", "09": "Ciudad de México",
    "10": "Durango", "11": "Guanajuato", "12": "Guerrero", "13": "Hidalgo", "14": "Jalisco",
    "15": "México", "16": "Michoacán", "17": "Morelos", "18": "Nayarit", "19": "Nuevo León",
    "20": "Oaxaca", "21": "Puebla", "22": "Querétaro", "23": "Quintana Roo", "24": "San Luis Potosí",
    "25": "Sinaloa", "26": "Sonora", "27": "Tabasco", "28": "Tamaulipas", "29": "Tlaxcala",
    "30": "Veracruz", "31": "Yucatán", "32": "Zacatecas",
}
# Entidades que registran el cinturón en la mayoría de los accidentes (CDMX, Puebla, Veracruz, Yucatán).
ESTADOS_BUEN_REGISTRO = ["09", "21", "30", "31"]

DIAS = {
    "lunes": "Lunes", "Lunes": "Lunes", "Martes": "Martes", "Miercoles": "Miércoles",
    "Miércoles": "Miércoles", "Jueves": "Jueves", "Viernes": "Viernes", "Sabado": "Sábado",
    "Sábado": "Sábado", "Domingo": "Domingo",
}
SIN_DATO = "Sin dato"

# Indicadores de tipo de vehículo (moto y bici quedan fuera de la población).
HAY_VEHICULO = {
    "hay_automovil": ["AUTOMOVIL"],
    "hay_campasaj": ["CAMPASAJ"],
    "hay_microbus": ["MICROBUS"],
    "hay_pascamion": ["PASCAMION"],
    "hay_omnibus": ["OMNIBUS"],
    "hay_camioneta": ["CAMIONETA"],
    "hay_camion": ["CAMION"],
    "hay_tractor": ["TRACTOR"],
    "hay_otro_vehiculo": ["TRANVIA", "FERROCARRI", "OTROVEHIC"],
}

# --- Conjuntos de variables -------------------------------------------------------------------
CATEGORICAS = [
    "TIPACCID", "CAUSAACCI", "CAPAROD", "zona", "SEXO", "ALIENTO", "CINTURON", "grupo_edad",
    "franja_horaria", "fin_de_semana", "n_vehiculos_cat", "mes", "entidad",
]
NUMERICAS = list(HAY_VEHICULO)
FEATURES = CATEGORICAS + NUMERICAS

# Muerte: ~10 eventos por parámetro, así que menos variables y categorías agrupadas.
CATEGORICAS_MUERTE = [
    "tipo_grupo", "zona_grupo", "SEXO", "ALIENTO", "CINTURON", "edad_grupo",
    "franja_horaria", "fin_de_semana", "n_vehiculos_grupo", "entidad",
]
NUMERICAS_MUERTE = ["hay_pesado"]
FEATURES_MUERTE = CATEGORICAS_MUERTE + NUMERICAS_MUERTE

# Categoría de referencia para las razones de momios (si no está presente se usa la más frecuente).
REFERENCIAS = {
    "TIPACCID": "Colisión con vehículo automotor",
    "tipo_grupo": "Colisión con vehículo automotor",
    "CAUSAACCI": "Conductor",
    "CAPAROD": "Pavimentada",
    "zona": "Urbana: Accidente en intersección",
    "zona_grupo": "Urbana",
    "SEXO": "Hombre",
    "ALIENTO": "No",
    "CINTURON": "Sí",
    "grupo_edad": "25-34",
    "edad_grupo": "25-54",
    "franja_horaria": "Tarde (12-17)",
    "fin_de_semana": "Entre semana",
    "n_vehiculos_cat": "2",
    "n_vehiculos_grupo": "2 o más",
    "mes": "01",
    "entidad": "Ciudad de México",
}


def features_de(objetivo: str) -> tuple[list[str], list[str]]:
    """(categóricas, numéricas) que usa cada objetivo."""
    if objetivo == "muerte_conductor":
        return CATEGORICAS_MUERTE, NUMERICAS_MUERTE
    return CATEGORICAS, NUMERICAS


def es_fuga(col: str) -> bool:
    """True si la columna es una consecuencia del accidente o una constante."""
    return col in FUGA or col in CONSTANTES or (col.isupper() and col.startswith(PREFIJOS_FUGA))


# --- Transformaciones -------------------------------------------------------------------------
def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    return df.assign(
        lesion_conductor=((df["CONDHERIDO"] + df["CONDMUERTO"]) > 0).astype(int),
        muerte_conductor=(df["CONDMUERTO"] > 0).astype(int),
    )


def poblacion_auto(df: pd.DataFrame) -> pd.DataFrame:
    """Accidentes sin motocicleta ni bicicleta."""
    return df[(df["MOTOCICLET"] == 0) & (df["BICICLETA"] == 0)].reset_index(drop=True)


def _texto(s: pd.Series) -> pd.Series:
    return s.astype("string").fillna(SIN_DATO).astype(object)


def derivar(df: pd.DataFrame) -> pd.DataFrame:
    """Agrega las variables derivadas usadas en el EDA y en los modelos (no modifica `df`)."""
    veh = df[VEHICULOS].astype(float).fillna(0)
    n_veh = veh.sum(axis=1).astype(int)
    dia = df["DIASEMANA"].map(DIAS)
    edad = pd.to_numeric(df["ID_EDAD"], errors="coerce").astype(float)
    hora = pd.to_numeric(df["ID_HORA"], errors="coerce").astype(float)
    grupo_edad = pd.cut(
        edad, [11, 17, 24, 34, 44, 54, 64, 98],
        labels=["12-17", "18-24", "25-34", "35-44", "45-54", "55-64", "65+"],
    )
    urbana = df["URBANA"] != "Sin accidente en esta zona"
    tipo = df["TIPACCID"].astype(object)
    tipos_muerte = {
        "Colisión con vehículo automotor", "Colisión con objeto fijo", "Salida del camino",
        "Volcadura", "Colisión con peatón (atropellamiento)",
    }
    pesado = veh[["CAMION", "TRACTOR", "PASCAMION", "OMNIBUS"]].sum(axis=1) > 0

    nuevas = {
        "dia": dia,
        "fin_de_semana": np.where(
            dia.isin(["Sábado", "Domingo"]), "Fin de semana",
            np.where(dia.isna(), SIN_DATO, "Entre semana"),
        ),
        "franja_horaria": _texto(pd.cut(
            hora, [-1, 5, 11, 17, 23],
            labels=["Madrugada (0-5)", "Mañana (6-11)", "Tarde (12-17)", "Noche (18-23)"],
        )),
        "grupo_edad": _texto(grupo_edad),
        "edad_grupo": _texto(pd.cut(edad, [11, 24, 54, 98], labels=["<25", "25-54", "55+"])),
        "n_vehiculos": n_veh,
        "n_vehiculos_cat": n_veh.clip(upper=4).map(
            {0: "0", 1: "1 (solo)", 2: "2", 3: "3", 4: "4+"}),
        "n_vehiculos_grupo": np.where(n_veh >= 2, "2 o más", "1 (solo)"),
        "zona": np.where(urbana, "Urbana: " + df["URBANA"].astype(str),
                         "Suburbana: " + df["SUBURBANA"].astype(str)),
        "zona_grupo": np.where(
            urbana, "Urbana",
            np.where(df["SUBURBANA"] == "Accidente en carretera estatal",
                     "Carretera estatal", "Camino rural u otro")),
        "tipo_grupo": tipo.where(tipo.isin(tipos_muerte), "Otro"),
        "mes": df["MES"].astype(str).str.zfill(2),
        "entidad": df["ID_ENTIDAD"].astype(str).str.zfill(2).map(ENTIDADES),
        "hay_pesado": pesado.astype(int),
    }
    nuevas |= {k: (veh[v].sum(axis=1) > 0).astype(int) for k, v in HAY_VEHICULO.items()}
    out = df.assign(**nuevas)
    for c in ["TIPACCID", "CAUSAACCI", "CAPAROD", "SEXO", "ALIENTO", "CINTURON"]:
        out[c] = _texto(out[c])
    return out


def preparar(datos: pd.DataFrame) -> pd.DataFrame:
    """Datos limpios -> población auto con objetivos y variables derivadas."""
    return derivar(poblacion_auto(add_targets(datos)))


def solo_cinturon_registrado(df: pd.DataFrame) -> pd.DataFrame:
    """Subconjunto del modelo B: CINTURON registrado (Sí/No)."""
    return df[df["CINTURON"].isin(["Sí", "No"])].reset_index(drop=True)


def matriz(df: pd.DataFrame, objetivo: str) -> pd.DataFrame:
    """Columnas explicativas para `objetivo`; falla si se cuela una columna con fuga."""
    cat, num = features_de(objetivo)
    cols = cat + num
    fugas = [c for c in cols if es_fuga(c)]
    if fugas:
        raise ValueError(f"Columnas con fuga de información como variables: {fugas}")
    return df[cols]


def agrupar_raras(
    df: pd.DataFrame, cols: list[str], y: str, min_eventos: int = 10, min_n: int = 30
) -> pd.DataFrame:
    """Une en "Otros (agrupados)" las categorías con pocos eventos o pocos registros.

    Evita la separación perfecta (OR infinitos) en las regresiones con pocos eventos.
    """
    nuevas = {}
    for c in cols:
        g = df.groupby(c, observed=True)[y].agg(["sum", "size"])
        raras = (g["sum"] < min_eventos) | (g["size"] < min_n)
        if not raras.any():
            continue
        # Si las raras juntas siguen siendo pocas, se unen a la categoría más frecuente.
        grupo = g[raras].sum()
        destino = "Otros (agrupados)"
        if grupo["sum"] < min_eventos or grupo["size"] < min_n:
            destino = g["size"].idxmax()
        nuevas[c] = df[c].where(~df[c].isin(g.index[raras]), destino)
    return df.assign(**nuevas)
