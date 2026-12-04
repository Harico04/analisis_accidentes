"""API de inferencia: probabilidad de lesión y muerte del conductor (modelo A).

Uso local: ``uv run uvicorn cinturon.api:app --reload``
"""

from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Literal

import joblib
import pandas as pd
import sklearn
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field, model_validator

from cinturon import monitoreo
from cinturon.config import load_config
from cinturon.features import ENTIDADES, OBJETIVOS, VEHICULOS, derivar, matriz

log = logging.getLogger(__name__)
ESTADO: dict = {}
MAX_LOTE = 10_000

TipoAccidente = Literal[
    "Colisión con vehículo automotor", "Colisión con objeto fijo", "Colisión con peatón (atropellamiento)",
    "Colisión con animal", "Colisión con ferrocarril", "Colisión con motocicleta",
    "Colisión con ciclista", "Salida del camino", "Volcadura", "Caída de pasajero", "Incendio", "Otro",
]
Urbana = Literal["Sin accidente en esta zona", "Accidente en intersección", "Accidente en no intersección"]
Suburbana = Literal[
    "Sin accidente en esta zona", "Accidente en carretera estatal", "Accidente en camino rural",
    "Accidentes en otro camino",
]
Dia = Literal["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]


class Accidente(BaseModel):
    """Un accidente con los campos originales de ATUS (antes de la limpieza derivada)."""

    TIPACCID: TipoAccidente
    URBANA: Urbana = "Accidente en intersección"
    SUBURBANA: Suburbana = "Sin accidente en esta zona"
    CAUSAACCI: Literal["Conductor", "Peatón o pasajero", "Falla del vehículo",
                       "Mala condición del camino", "Otra"] = "Conductor"
    CAPAROD: Literal["Pavimentada", "No pavimentada"] = "Pavimentada"
    SEXO: Literal["Hombre", "Mujer"]
    ALIENTO: Literal["Sí", "No", "Se ignora"] = "Se ignora"
    CINTURON: Literal["Sí", "No", "Se ignora"] = "Se ignora"
    ID_EDAD: int | None = Field(None, ge=12, le=98, description="Edad del conductor responsable")
    ID_HORA: int | None = Field(None, ge=0, le=23)
    DIASEMANA: Dia | None = None
    MES: int = Field(..., ge=1, le=12)
    ID_ENTIDAD: str = Field(..., pattern=r"^\d{2}$", description="Clave INEGI, p. ej. '09'")
    AUTOMOVIL: int = Field(0, ge=0)
    CAMPASAJ: int = Field(0, ge=0)
    MICROBUS: int = Field(0, ge=0)
    PASCAMION: int = Field(0, ge=0)
    OMNIBUS: int = Field(0, ge=0)
    TRANVIA: int = Field(0, ge=0)
    CAMIONETA: int = Field(0, ge=0)
    CAMION: int = Field(0, ge=0)
    TRACTOR: int = Field(0, ge=0)
    FERROCARRI: int = Field(0, ge=0)
    MOTOCICLET: int = Field(0, ge=0)
    BICICLETA: int = Field(0, ge=0)
    OTROVEHIC: int = Field(0, ge=0)

    @model_validator(mode="after")
    def _en_poblacion(self):
        if self.ID_ENTIDAD not in ENTIDADES:
            raise ValueError(f"ID_ENTIDAD desconocida: {self.ID_ENTIDAD}")
        if self.MOTOCICLET > 0 or self.BICICLETA > 0:
            raise ValueError(
                "El modelo cubre accidentes sin motocicleta ni bicicleta (otra población y mecanismo)"
            )
        return self

    model_config = {
        "json_schema_extra": {
            "examples": [{
                "TIPACCID": "Salida del camino", "URBANA": "Sin accidente en esta zona",
                "SUBURBANA": "Accidente en carretera estatal", "SEXO": "Hombre", "ALIENTO": "Sí",
                "CINTURON": "No", "ID_EDAD": 22, "ID_HORA": 3, "DIASEMANA": "Sábado", "MES": 6,
                "ID_ENTIDAD": "21", "AUTOMOVIL": 1,
            }]
        }
    }


class Prediccion(BaseModel):
    p_lesion: float
    p_muerte: float
    modelos: dict[str, str]


def a_dataframe(accidentes: list[Accidente]) -> pd.DataFrame:
    df = pd.DataFrame([a.model_dump() for a in accidentes])
    df["MES"] = df["MES"].astype(str).str.zfill(2)
    for c in VEHICULOS:
        df[c] = df[c].astype(int)
    return derivar(df)


def cargar(models_dir, reports_dir) -> dict:
    estado: dict = {"reports_dir": reports_dir}
    manifest_path = models_dir / "manifest.json"
    if not manifest_path.exists():
        return estado
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("sklearn") not in (None, sklearn.__version__):
        log.warning("Modelos entrenados con scikit-learn %s, instalado %s: pueden no ser compatibles",
                    manifest["sklearn"], sklearn.__version__)
    estado["manifest"] = manifest
    estado["modelos"] = {
        y: joblib.load(models_dir / manifest["modelos"][manifest["servidos"][y]]["archivo"])
        for y in OBJETIVOS
    }
    return estado


@asynccontextmanager
async def lifespan(app: FastAPI):
    cfg = load_config()
    ESTADO.update(cargar(cfg.models_dir, cfg.reports_dir))
    ESTADO.update(monitoreo_dir=cfg.monitoreo_dir, umbral_desvio=cfg.umbral_desvio,
                  n_minimo_alerta=cfg.n_minimo_alerta)
    yield
    ESTADO.clear()


app = FastAPI(
    title="Cinturón · severidad para el conductor",
    description="Probabilidad de que el conductor resulte lesionado o muerto en un accidente de "
    "automóvil (INEGI ATUS 2023). Asociativo, no causal.",
    version="0.1.0",
    lifespan=lifespan,
)


def _requiere_modelos() -> dict:
    if "modelos" not in ESTADO:
        raise HTTPException(503, "No hay modelos entrenados: ejecuta el pipeline primero")
    return ESTADO["modelos"]


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "modelos_cargados": "modelos" in ESTADO,
        "version": ESTADO.get("manifest", {}).get("version"),
    }


@app.get("/modelo")
def modelo() -> dict:
    _requiere_modelos()
    metricas_path = ESTADO["reports_dir"] / "metricas.json"
    metricas = json.loads(metricas_path.read_text()) if metricas_path.exists() else {}
    servidos = ESTADO["manifest"]["servidos"]
    return {
        "version": ESTADO["manifest"].get("version"),
        "manifest": ESTADO["manifest"],
        "metricas_servidos": {y: metricas.get(nombre) for y, nombre in servidos.items()},
    }


@app.get("/factores")
def factores(objetivo: Literal["lesion_conductor", "muerte_conductor"] = "lesion_conductor") -> dict:
    """Razones de momios (modelos A y B) y sensibilidad del efecto del cinturón."""
    rd = ESTADO.get("reports_dir")
    if rd is None or not (rd / "odds_ratios.csv").exists():
        raise HTTPException(503, "No hay reportes: ejecuta el pipeline primero")
    ors = pd.read_csv(rd / "odds_ratios.csv")
    ors = ors[ors["objetivo"] == objetivo].round(4)
    sens = pd.read_csv(rd / "sensibilidad_cinturon.csv")
    sens = sens[sens["objetivo"] == objetivo].round(4)
    return {
        "odds_ratios": ors.to_dict(orient="records"),
        "sensibilidad_cinturon": sens.to_dict(orient="records"),
    }


def _predecir(accidentes: list[Accidente], origen: str = "api") -> list[Prediccion]:
    modelos = _requiere_modelos()
    t0 = time.perf_counter()
    df = a_dataframe(accidentes)
    p = {y: modelos[y].predict_proba(matriz(df, y))[:, 1] for y in OBJETIVOS}
    nombres = ESTADO["manifest"]["servidos"]
    monitoreo.registrar(
        ESTADO.get("monitoreo_dir"), [a.model_dump() for a in accidentes],
        p["lesion_conductor"], p["muerte_conductor"],
        version=ESTADO["manifest"].get("version"), origen=origen,
        latencia_ms=(time.perf_counter() - t0) * 1000,
    )
    return [
        Prediccion(p_lesion=float(pl), p_muerte=float(pm), modelos=nombres)
        for pl, pm in zip(p["lesion_conductor"], p["muerte_conductor"])
    ]


OrigenHeader = Header(
    "api", alias="X-Origen", max_length=40, pattern=r"^[\w-]+$",
    description="Quién pide la predicción (p. ej. 'simulador'); el monitoreo resume por origen",
)


@app.post("/predict")
def predict(accidente: Accidente, origen: str = OrigenHeader) -> Prediccion:
    return _predecir([accidente], origen)[0]


@app.post("/predict/lote")
def predict_lote(accidentes: list[Accidente], origen: str = OrigenHeader) -> list[Prediccion]:
    if len(accidentes) > MAX_LOTE:
        raise HTTPException(413, f"Máximo {MAX_LOTE} accidentes por solicitud")
    if not accidentes:
        return []
    return _predecir(accidentes, origen)


@app.get("/monitoreo")
def monitorear() -> dict:
    """Predicciones servidas por origen, comparadas con la probabilidad media de prueba."""
    _requiere_modelos()
    metricas_path = ESTADO["reports_dir"] / "metricas.json"
    metricas = json.loads(metricas_path.read_text()) if metricas_path.exists() else {}
    referencia = {y: metricas.get(nombre) for y, nombre in ESTADO["manifest"]["servidos"].items()}
    return {
        "version": ESTADO["manifest"].get("version"),
        **monitoreo.resumen(
            monitoreo.leer(ESTADO.get("monitoreo_dir")), referencia,
            ESTADO.get("umbral_desvio", 0.5), ESTADO.get("n_minimo_alerta", 100),
        ),
    }
