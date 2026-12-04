"""Entrenamiento de los modelos A y B y comprobaciones del efecto del cinturón.

* **Modelo A** (todos los datos): "Se ignora" como categoría propia en CINTURON y ALIENTO,
  entidad como efecto fijo. Estima los demás factores y es el que sirve la API.
* **Modelo B** (cinturón registrado, Sí/No): efecto del cinturón con efectos fijos por entidad.
  Sus probabilidades se recalibran a la tasa base de los datos completos.

Uso: ``uv run python -m cinturon.train``
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
import sklearn
import statsmodels.api as sm
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split

from cinturon.config import Config, load_config
from cinturon.features import (
    ESTADOS_BUEN_REGISTRO,
    OBJETIVOS,
    REFERENCIAS,
    agrupar_raras,
    features_de,
    matriz,
    preparar,
    solo_cinturon_registrado,
)
from cinturon.modelos import Recalibrado, hgb, logistica, logit
from cinturon.stats import sensibilidad_cinturon

log = logging.getLogger(__name__)

C_LOGISTICA = {"lesion_conductor": 1.0, "muerte_conductor": 0.1}


# --- Razones de momios (statsmodels) ----------------------------------------------------------
def diseno(df: pd.DataFrame, categoricas: list[str], numericas: list[str]) -> pd.DataFrame:
    """Matriz de diseño con indicadores y categoría de referencia explícita (REFERENCIAS)."""
    cols = {"const": np.ones(len(df))}
    for c in categoricas:
        niveles = df[c].value_counts()
        ref = REFERENCIAS.get(c)
        if ref not in niveles.index:
            ref = niveles.index[0]
        for nivel in sorted(niveles.index.drop(ref), key=str):
            cols[f"{c}[{nivel}]"] = (df[c] == nivel).to_numpy(dtype=float)
    for c in numericas:
        cols[c] = df[c].to_numpy(dtype=float)
    return pd.DataFrame(cols, index=df.index)


def odds_ratios(df: pd.DataFrame, y: str, categoricas: list[str], numericas: list[str]) -> pd.DataFrame:
    """Regresión logística (GLM binomial) con OR e IC 95 %."""
    df = agrupar_raras(df, categoricas, y)
    # Indicadores con muy pocos eventos en el subconjunto producen OR infinitos: se omiten.
    numericas = [c for c in numericas if df.loc[df[c] > 0, y].sum() >= 5]
    X = diseno(df, categoricas, numericas)
    X = X.loc[:, X.std() > 0].assign(const=1.0)  # quita niveles que quedaron vacíos
    res = sm.GLM(df[y].astype(float), X, family=sm.families.Binomial()).fit()
    ic = res.conf_int()
    out = pd.DataFrame(
        {
            "or": np.exp(res.params),
            "li": np.exp(ic[0]),
            "ls": np.exp(ic[1]),
            "p": res.pvalues,
        }
    ).drop(index="const")
    out.index.name = "termino"
    out.insert(0, "variable", [t.split("[")[0] for t in out.index])
    log.info("GLM %s: n=%d eventos=%d parámetros=%d", y, len(df), int(df[y].sum()), X.shape[1])
    return out


# --- Evaluación -------------------------------------------------------------------------------
def metricas(y, p) -> dict:
    frac, media = calibration_curve(y, p, n_bins=10, strategy="quantile")
    return {
        "n": len(y),
        "tasa_base": float(np.mean(y)),
        "prob_media": float(np.mean(p)),
        "pr_auc": float(average_precision_score(y, p)),
        "roc_auc": float(roc_auc_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "calibracion": {"prob_predicha": media.tolist(), "frac_observada": frac.tolist()},
    }


def dependencia_parcial(modelo, X: pd.DataFrame, cols: list[str], n: int, seed: int) -> pd.DataFrame:
    """Probabilidad media predicha fijando cada nivel de cada variable (dependencia parcial)."""
    X = X.sample(min(n, len(X)), random_state=seed)
    filas = []
    for c in cols:
        for nivel in X[c].value_counts().index:
            p = modelo.predict_proba(X.assign(**{c: nivel}))[:, 1].mean()
            filas.append({"variable": c, "nivel": nivel, "prob_media": float(p)})
    return pd.DataFrame(filas)


# --- Programa principal -----------------------------------------------------------------------
def entrenar(cfg: Config, datos: pd.DataFrame) -> dict:
    cfg.models_dir.mkdir(parents=True, exist_ok=True)
    cfg.reports_dir.mkdir(parents=True, exist_ok=True)

    df = preparar(datos)
    reg = solo_cinturon_registrado(df)
    log.info("Población auto: %d filas; cinturón registrado: %d", len(df), len(reg))

    metr: dict = {}
    manifest: dict = {"modelos": {}, "servidos": {}}
    importancias, dependencias, ors, comparaciones = [], [], [], []

    for y in OBJETIVOS:
        cat, num = features_de(y)
        idx_tr, idx_te = train_test_split(
            df.index, test_size=cfg.test_size, stratify=df[y], random_state=cfg.seed
        )
        tr, te = df.loc[idx_tr], df.loc[idx_te]

        # Modelo A: logística y gradient boosting.
        candidatos = {
            "logistica": logistica(cat, num, C=C_LOGISTICA[y]),
            "hgb": hgb(cat, num, cfg.hgb, cfg.seed),
        }
        for metodo, modelo in candidatos.items():
            modelo.fit(matriz(tr, y), tr[y])
            nombre = f"A_{y}_{metodo}"
            metr[nombre] = metricas(te[y], modelo.predict_proba(matriz(te, y))[:, 1])
            joblib.dump(modelo, cfg.models_dir / f"{nombre}.joblib")
            manifest["modelos"][nombre] = {"archivo": f"{nombre}.joblib", "modelo": "A",
                                           "objetivo": y, "metodo": metodo}
            log.info("%s PR-AUC=%.3f", nombre, metr[nombre]["pr_auc"])

        mejor = max(candidatos, key=lambda m: metr[f"A_{y}_{m}"]["pr_auc"])
        manifest["servidos"][y] = f"A_{y}_{mejor}"

        # Importancia por permutación y dependencia parcial del gradient boosting.
        modelo_hgb = candidatos["hgb"]
        Xte = matriz(te, y)
        muestra = Xte.sample(min(cfg.permutation_sample, len(Xte)), random_state=cfg.seed)
        imp = permutation_importance(
            modelo_hgb, muestra, te.loc[muestra.index, y], scoring="average_precision",
            n_repeats=cfg.permutation_repeats, random_state=cfg.seed, n_jobs=-1,
        )
        imp_df = pd.DataFrame(
            {"objetivo": y, "variable": muestra.columns,
             "importancia": imp.importances_mean, "de": imp.importances_std}
        ).sort_values("importancia", ascending=False)
        importancias.append(imp_df)
        top = imp_df["variable"].head(6).tolist()
        dependencias.append(
            dependencia_parcial(modelo_hgb, Xte, top, n=5000, seed=cfg.seed).assign(objetivo=y)
        )

        # Modelo B: cinturón registrado, mismo corte entrenamiento/prueba.
        tr_b = tr[tr["CINTURON"].isin(["Sí", "No"])]
        te_b = te[te["CINTURON"].isin(["Sí", "No"])]
        modelo_b = logistica(cat, num, C=C_LOGISTICA[y]).fit(matriz(tr_b, y), tr_b[y])
        desplazamiento = float(logit(tr[y].mean()) - logit(tr_b[y].mean()))
        recal = Recalibrado(modelo_b, desplazamiento)
        nombre = f"B_{y}_logistica"
        metr[nombre] = metricas(te_b[y], modelo_b.predict_proba(matriz(te_b, y))[:, 1])
        metr[nombre]["desplazamiento_logit"] = desplazamiento
        metr[nombre]["prob_media_recalibrada"] = float(
            recal.predict_proba(matriz(te_b, y))[:, 1].mean()
        )
        joblib.dump(recal, cfg.models_dir / f"{nombre}.joblib")
        manifest["modelos"][nombre] = {"archivo": f"{nombre}.joblib", "modelo": "B",
                                       "objetivo": y, "metodo": "logistica recalibrada"}
        manifest["modelos"].update({k: v | {"categoricas": cat, "numericas": num}
                                    for k, v in manifest["modelos"].items()
                                    if v["objetivo"] == y})

        # Razones de momios con todos los datos (inferencia, no predicción).
        or_a = odds_ratios(df, y, cat, num).assign(modelo="A", objetivo=y)
        or_b = odds_ratios(reg, y, cat, num).assign(modelo="B", objetivo=y)
        ors += [or_a, or_b]
        if y == "lesion_conductor":
            br = reg[reg["ID_ENTIDAD"].isin(ESTADOS_BUEN_REGISTRO)]
            ors.append(odds_ratios(br, y, cat, num).assign(modelo="B buen registro", objetivo=y))
        comp = or_a[["variable", "or"]].rename(columns={"or": "or_A"}).join(
            or_b["or"].rename("or_B"), how="inner"
        )
        comparaciones.append(comp.assign(objetivo=y, cociente=comp["or_B"] / comp["or_A"]))

    # Sensibilidad del efecto del cinturón.
    sens = pd.concat(
        {y: sensibilidad_cinturon(df, y, buen_registro=ESTADOS_BUEN_REGISTRO) for y in OBJETIVOS},
        names=["objetivo", "estimacion"],
    )

    sens.to_csv(cfg.reports_dir / "sensibilidad_cinturon.csv")
    pd.concat(ors).to_csv(cfg.reports_dir / "odds_ratios.csv")
    pd.concat(comparaciones).to_csv(cfg.reports_dir / "comparacion_A_B.csv")
    pd.concat(importancias).to_csv(cfg.reports_dir / "importancia_permutacion.csv", index=False)
    pd.concat(dependencias).to_csv(cfg.reports_dir / "dependencia_parcial.csv", index=False)
    (cfg.reports_dir / "metricas.json").write_text(json.dumps(metr, indent=2, ensure_ascii=False))

    meta_path = cfg.processed_path.with_suffix(".json")
    manifest |= {
        "entrenado": datetime.now(UTC).isoformat(timespec="seconds"),
        "sklearn": sklearn.__version__,
        "datos": json.loads(meta_path.read_text()) if meta_path.exists() else {},
        "n_poblacion": len(df),
        "n_cinturon_registrado": len(reg),
    }
    (cfg.models_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False)
    )
    return manifest


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    cfg = load_config()
    manifest = entrenar(cfg, pd.read_parquet(cfg.processed_path))
    log.info("Modelos servidos: %s", manifest["servidos"])


if __name__ == "__main__":
    main()
