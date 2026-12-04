"""Monitoreo de la API en producción: bitácora de predicciones y resumen contra el entrenamiento.

Cada predicción se agrega como una línea JSON a ``<dir>/predicciones.jsonl``. ``resumen`` la lee y
compara, por origen de la solicitud (``api``, ``simulador``...), la probabilidad media servida con la
probabilidad media y la tasa base del conjunto de prueba (``reportes/metricas.json`` de la versión
publicada). Con al menos ``n_minimo`` predicciones, una desviación relativa mayor que ``umbral``
levanta una alerta: indicio de que el tráfico (o el mundo) ya no se parece a los datos de entrenamiento.
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import UTC, datetime
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)
ARCHIVO = "predicciones.jsonl"
CAMPOS = ["TIPACCID", "CINTURON", "ALIENTO", "SEXO", "ID_ENTIDAD", "ID_EDAD", "ID_HORA"]
_CANDADO = threading.Lock()


def registrar(
    directorio: Path | None,
    entradas: list[dict],
    p_lesion: list[float],
    p_muerte: list[float],
    *,
    version: str | None,
    origen: str,
    latencia_ms: float,
) -> None:
    """Agrega una línea por predicción. Nunca lanza: si falla, solo deja un aviso en el log."""
    if directorio is None:
        return
    ts = datetime.now(UTC).isoformat(timespec="seconds")
    lineas = [
        json.dumps(
            {
                "ts": ts, "version": version, "origen": origen,
                "latencia_ms": round(latencia_ms / len(entradas), 3), "n_lote": len(entradas),
                **{c: e.get(c) for c in CAMPOS},
                "p_lesion": round(float(pl), 6), "p_muerte": round(float(pm), 6),
            },
            ensure_ascii=False,
        )
        for e, pl, pm in zip(entradas, p_lesion, p_muerte)
    ]
    try:
        directorio.mkdir(parents=True, exist_ok=True)
        with _CANDADO, open(directorio / ARCHIVO, "a", encoding="utf-8") as f:
            f.write("\n".join(lineas) + "\n")
    except OSError as e:
        log.warning("No se pudo escribir la bitácora de monitoreo en %s: %s", directorio, e)


def leer(directorio: Path | None) -> list[dict]:
    ruta = directorio / ARCHIVO if directorio else None
    if ruta is None or not ruta.exists():
        return []
    registros = []
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        try:
            registros.append(json.loads(linea))
        except json.JSONDecodeError:
            continue  # línea truncada (p. ej. un corte a media escritura)
    return registros


def _comparar(media: float, referencia: dict | None, umbral: float, suficiente: bool) -> dict:
    if not referencia:
        return {"media_servida": media}
    esperada = referencia["prob_media"]
    desvio = (media - esperada) / esperada if esperada else None
    return {
        "media_servida": round(media, 6),
        "media_prueba": round(esperada, 6),
        "tasa_base_prueba": round(referencia["tasa_base"], 6),
        "desvio_relativo": None if desvio is None else round(desvio, 4),
        "alerta": suficiente and desvio is not None and abs(desvio) > umbral,
    }


def resumen(
    registros: list[dict], referencia: dict[str, dict | None], umbral: float, n_minimo: int = 100
) -> dict:
    """Resumen por origen. ``referencia``: métricas de prueba de cada objetivo servido."""
    por_origen: dict[str, list[dict]] = {}
    for r in registros:
        por_origen.setdefault(r.get("origen", "api"), []).append(r)
    salida = {}
    for origen, rs in sorted(por_origen.items()):
        lat = np.array([r["latencia_ms"] for r in rs])
        suficiente = len(rs) >= n_minimo
        salida[origen] = {
            "n": len(rs),
            "desde": min(r["ts"] for r in rs),
            "hasta": max(r["ts"] for r in rs),
            "versiones": sorted({str(r.get("version")) for r in rs}),
            "lesion_conductor": _comparar(
                float(np.mean([r["p_lesion"] for r in rs])), referencia.get("lesion_conductor"), umbral,
                suficiente,
            ),
            "muerte_conductor": _comparar(
                float(np.mean([r["p_muerte"] for r in rs])), referencia.get("muerte_conductor"), umbral,
                suficiente,
            ),
            "latencia_ms": {"p50": round(float(np.percentile(lat, 50)), 3),
                            "p95": round(float(np.percentile(lat, 95)), 3)},
            "proporcion_se_ignora": {
                c: round(sum(r.get(c) == "Se ignora" for r in rs) / len(rs), 4)
                for c in ("CINTURON", "ALIENTO")
            },
        }
    return {
        "n_total": len(registros),
        "umbral_desvio": umbral,
        "n_minimo_alerta": n_minimo,
        "por_origen": salida,
        "nota": "La media de 'simulador' no es comparable con la de prueba: son escenarios "
        "hipotéticos y sus variantes, no accidentes reales.",
    }
