"""Simulador de riesgo: probabilidad de lesión y muerte del conductor con los modelos servidos.

Si ``CINTURON_API_URL`` está definida (en compose: http://api:8000), cada cambio del formulario manda
el escenario y sus variantes en una sola petición a ``POST /predict/lote`` de la API. Si la API no
responde, se usa la inferencia local, que sigue exactamente el mismo camino que la API
(`api.Accidente` → `api.a_dataframe` → `matriz`) con los mismos archivos de modelo.
"""

from __future__ import annotations

import logging
import os
import time
from functools import lru_cache

import numpy as np
import pandas as pd
import requests

from cinturon import api
from cinturon.config import ROOT, load_config
from cinturon.features import OBJETIVOS, matriz

log = logging.getLogger(__name__)
TIMEOUT = 3  # segundos
_SESION = requests.Session()
_SALUD: dict = {"t": 0.0, "url": None, "info": None}

TIPOS = [
    "Colisión con vehículo automotor",
    "Colisión con objeto fijo",
    "Salida del camino",
    "Volcadura",
    "Colisión con peatón (atropellamiento)",
    "Colisión con animal",
    "Colisión con ferrocarril",
    "Caída de pasajero",
    "Incendio",
    "Otro",
]
ZONAS = {
    "Urbana: en intersección": ("Accidente en intersección", "Sin accidente en esta zona"),
    "Urbana: fuera de intersección": ("Accidente en no intersección", "Sin accidente en esta zona"),
    "Carretera estatal": ("Sin accidente en esta zona", "Accidente en carretera estatal"),
    "Camino rural": ("Sin accidente en esta zona", "Accidente en camino rural"),
    "Otro camino": ("Sin accidente en esta zona", "Accidentes en otro camino"),
}
VEHICULOS = {
    "Automóvil": "AUTOMOVIL",
    "Camioneta": "CAMIONETA",
    "Camión de carga": "CAMION",
    "Microbús": "MICROBUS",
    "Autobús de pasajeros": "PASCAMION",
    "Ómnibus": "OMNIBUS",
    "Camioneta de pasajeros": "CAMPASAJ",
    "Tractor": "TRACTOR",
}
NINGUNO = "Ninguno (un solo vehículo)"
DIAS = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]

DEFECTO = {
    "TIPACCID": "Colisión con vehículo automotor",
    "zona": "Urbana: en intersección",
    "ID_ENTIDAD": "09",
    "ID_HORA": 14,
    "DIASEMANA": "Miércoles",
    "MES": 6,
    "ID_EDAD": 35,
    "SEXO": "Hombre",
    "ALIENTO": "No",
    "CINTURON": "Sí",
    "vehiculo": "Automóvil",
    "otro": "Automóvil",
    "CAUSAACCI": "Conductor",
    "CAPAROD": "Pavimentada",
}


@lru_cache(maxsize=1)
def estado() -> dict:
    """Modelos servidos (manifest de models/ o, si no hay, de artefactos/<versión>/modelos)."""
    cfg = load_config()
    version = os.environ.get("MODELO_VERSION", "v1")
    for d in (cfg.models_dir, ROOT / "artefactos" / version / "modelos"):
        if (d / "manifest.json").exists():
            e = api.cargar(d, cfg.reports_dir)
            if "modelos" in e:
                return e
    return {}


def disponible() -> bool:
    return bool(estado()) or info_api()["ok"]


def escenario(form: dict) -> api.Accidente:
    """Formulario simple → accidente con los campos de ATUS (validado como en la API)."""
    f = DEFECTO | {k: v for k, v in form.items() if v is not None}
    urbana, suburbana = ZONAS[f["zona"]]
    vehiculos = dict.fromkeys(VEHICULOS.values(), 0)
    vehiculos[VEHICULOS[f["vehiculo"]]] += 1
    if f["otro"] != NINGUNO:
        vehiculos[VEHICULOS[f["otro"]]] += 1
    return api.Accidente(
        TIPACCID=f["TIPACCID"],
        URBANA=urbana,
        SUBURBANA=suburbana,
        CAUSAACCI=f["CAUSAACCI"],
        CAPAROD=f["CAPAROD"],
        SEXO=f["SEXO"],
        ALIENTO=f["ALIENTO"],
        CINTURON=f["CINTURON"],
        ID_EDAD=int(f["ID_EDAD"]),
        ID_HORA=int(f["ID_HORA"]),
        DIASEMANA=f["DIASEMANA"],
        MES=int(f["MES"]),
        ID_ENTIDAD=f["ID_ENTIDAD"],
        **vehiculos,
    )


def api_url() -> str | None:
    url = os.environ.get("CINTURON_API_URL", "").strip()
    return url.rstrip("/") or None


def info_api() -> dict:
    """Estado de la API (``GET /health``), en caché ~30 s: {"ok", "version", "url"}."""
    url = api_url()
    if url is None:
        return {"ok": False, "version": None, "url": None}
    if _SALUD["url"] == url and time.monotonic() - _SALUD["t"] < 30:
        return _SALUD["info"]
    try:
        r = _SESION.get(f"{url}/health", timeout=TIMEOUT)
        r.raise_for_status()
        d = r.json()
        info = {"ok": bool(d.get("modelos_cargados")), "version": d.get("version"), "url": url}
    except (requests.RequestException, ValueError):
        info = {"ok": False, "version": None, "url": url}
    _SALUD.update(t=time.monotonic(), url=url, info=info)
    return info


def _predecir_api(url: str, accidentes: list[api.Accidente]) -> pd.DataFrame:
    r = _SESION.post(
        f"{url}/predict/lote",
        json=[a.model_dump(mode="json") for a in accidentes],
        headers={"X-Origen": "simulador"},  # el monitoreo de la API lo separa del tráfico real
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    datos = r.json()
    return pd.DataFrame(
        {"p_lesion": [d["p_lesion"] for d in datos], "p_muerte": [d["p_muerte"] for d in datos]}
    )


def _predecir_local(accidentes: list[api.Accidente]) -> pd.DataFrame:
    modelos = estado()["modelos"]
    df = api.a_dataframe(accidentes)
    return pd.DataFrame(
        {f"p_{y.split('_')[0]}": modelos[y].predict_proba(matriz(df, y))[:, 1] for y in OBJETIVOS}
    )


def predecir(accidentes: list[api.Accidente]) -> pd.DataFrame:
    """p_lesion y p_muerte por accidente; ``attrs["fuente"]`` dice si vino de la API o local."""
    url = api_url()
    if url is not None:
        try:
            p = _predecir_api(url, accidentes)
            p.attrs["fuente"] = "API"
            return p
        except (requests.RequestException, ValueError, KeyError) as e:
            log.warning("API no disponible en %s (%s): inferencia local", url, e)
            _SALUD.update(t=0.0)  # vuelve a consultar /health en el siguiente cambio
    p = _predecir_local(accidentes)
    p.attrs["fuente"] = "local"
    return p


def variantes(form: dict) -> pd.DataFrame:
    """El escenario y qué pasaría si cambia una sola cosa (solo las variantes distintas)."""
    f = DEFECTO | {k: v for k, v in form.items() if v is not None}
    casos: list[tuple[str, dict]] = [("Tu escenario", f)]
    for valor, texto in (("Sí", "Con cinturón"), ("No", "Sin cinturón")):
        if f["CINTURON"] != valor:
            casos.append((texto, f | {"CINTURON": valor}))
    for valor, texto in (("No", "Sin alcohol"), ("Sí", "Con alcohol")):
        if f["ALIENTO"] != valor:
            casos.append((texto, f | {"ALIENTO": valor}))
    if not 12 <= int(f["ID_HORA"]) <= 17:
        casos.append(("De día (14 h)", f | {"ID_HORA": 14}))
    if not 35 <= int(f["ID_EDAD"]) <= 44:
        casos.append(("Conductor de 40 años", f | {"ID_EDAD": 40}))
    if not f["zona"].startswith("Urbana"):
        casos.append(("En zona urbana", f | {"zona": "Urbana: en intersección"}))
    if f["otro"] == NINGUNO:
        casos.append(("Con otro automóvil", f | {"otro": "Automóvil"}))
    p = predecir([escenario(c) for _, c in casos])
    out = p.assign(escenario=[n for n, _ in casos], base=np.arange(len(casos)) == 0)
    out.attrs["fuente"] = p.attrs["fuente"]
    return out


def tasas_base() -> dict[str, float]:
    """Tasa observada de cada desenlace en los datos de entrenamiento (2023)."""
    from cinturon.tablero.agregados import cargar_reportes

    met = cargar_reportes().get("metricas", {})
    servidos = estado().get("manifest", {}).get("servidos", {})
    return {y: met.get(servidos.get(y, ""), {}).get("tasa_base", np.nan) for y in OBJETIVOS}
