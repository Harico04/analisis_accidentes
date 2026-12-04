"""Carga de configuración desde config.yaml."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(os.environ.get("CINTURON_ROOT", Path.cwd()))


@dataclass
class Config:
    url: str
    years: list[int]
    raw_dir: Path
    processed_path: Path
    seed: int
    test_size: float
    hgb: dict[str, Any]
    permutation_repeats: int
    permutation_sample: int
    models_dir: Path
    reports_dir: Path
    tablero_years: list[int] = field(default_factory=list)
    tablero_dir: Path = ROOT / "data" / "tablero"
    monitoreo_dir: Path = ROOT / "monitoreo"
    umbral_desvio: float = 0.5
    n_minimo_alerta: int = 100
    extra: dict[str, Any] = field(default_factory=dict)


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path or os.environ.get("CINTURON_CONFIG", ROOT / "config.yaml"))
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    d, m, p = raw["data"], raw["model"], raw["paths"]
    t = raw.get("tablero", {})
    mon = raw.get("monitoreo", {})
    return Config(
        url=d["url"],
        years=[int(y) for y in d["years"]],
        raw_dir=ROOT / d["raw_dir"],
        processed_path=ROOT / d["processed_path"],
        seed=int(m["seed"]),
        test_size=float(m["test_size"]),
        hgb=dict(m.get("hgb", {})),
        permutation_repeats=int(m.get("permutation_repeats", 5)),
        permutation_sample=int(m.get("permutation_sample", 50000)),
        models_dir=ROOT / p["models_dir"],
        reports_dir=ROOT / p["reports_dir"],
        # Años del dashboard (por omisión, los de entrenamiento).
        tablero_years=[int(y) for y in t.get("years", d["years"])],
        tablero_dir=ROOT / t.get("dir", "data/tablero"),
        # Bitácora de predicciones de la API; CINTURON_MONITOREO_DIR la reubica.
        monitoreo_dir=Path(
            os.environ.get("CINTURON_MONITOREO_DIR") or ROOT / mon.get("dir", "monitoreo")
        ),
        umbral_desvio=float(mon.get("umbral_desvio", 0.5)),
        n_minimo_alerta=int(mon.get("n_minimo_alerta", 100)),
    )
