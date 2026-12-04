"""Estimadores serializables (deben poder importarse sin dependencias de entrenamiento)."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


class Recalibrado(BaseEstimator, ClassifierMixin):
    """Desplaza el logit de un modelo ya ajustado.

    El modelo B se ajusta en el subconjunto con cinturón registrado, donde los lesionados están
    sobrerrepresentados: sus OR siguen siendo válidos (lógica caso-control), pero sus probabilidades
    están infladas. `desplazamiento = logit(tasa_completa) - logit(tasa_subconjunto)`.
    """

    def __init__(self, modelo, desplazamiento: float):
        self.modelo = modelo
        self.desplazamiento = desplazamiento

    @property
    def classes_(self):
        return self.modelo.classes_

    def predict_proba(self, X):
        z = logit(self.modelo.predict_proba(X)[:, 1]) + self.desplazamiento
        p = 1 / (1 + np.exp(-z))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def logistica(categoricas: list[str], numericas: list[str], C: float = 1.0) -> Pipeline:
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=30), categoricas),
            ("num", "passthrough", numericas),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([("pre", pre), ("clf", LogisticRegression(C=C, max_iter=3000))])


def hgb(categoricas: list[str], numericas: list[str], params: dict, seed: int) -> Pipeline:
    pre = ColumnTransformer(
        [
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=np.nan),
                categoricas,
            ),
            ("num", "passthrough", numericas),
        ],
        verbose_feature_names_out=False,
    )
    es_cat = [True] * len(categoricas) + [False] * len(numericas)
    clf = HistGradientBoostingClassifier(categorical_features=es_cat, random_state=seed, **params)
    return Pipeline([("pre", pre), ("clf", clf)])
