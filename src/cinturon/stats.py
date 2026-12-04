"""Estadísticos compartidos por el cuaderno y el entrenamiento.

Razones de momios (OR) crudas, estratificadas (Mantel-Haenszel) y cotas de sensibilidad para
el cinturón, cuyo faltante ("Se ignora") no es aleatorio.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

Z95 = 1.959964


def wilson(exitos, n, z: float = Z95):
    """Intervalo de Wilson para una proporción. Devuelve (p, li, ls); acepta escalares o arreglos."""
    exitos = np.asarray(exitos, dtype=float)
    n = np.asarray(n, dtype=float)
    p = exitos / n
    den = 1 + z**2 / n
    centro = (p + z**2 / (2 * n)) / den
    medio = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / den
    return p, centro - medio, centro + medio


def odds_ratio_2x2(a: float, b: float, c: float, d: float, z: float = Z95) -> dict:
    """OR de una tabla 2x2 con IC de Woolf.

    a = expuestos con desenlace, b = expuestos sin desenlace,
    c = no expuestos con desenlace, d = no expuestos sin desenlace.
    Si hay una celda en cero se aplica la corrección de Haldane (+0.5).
    """
    a, b, c, d = (float(x) for x in (a, b, c, d))
    if min(a, b, c, d) == 0:
        a, b, c, d = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    log_or = np.log(a * d / (b * c))
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return {
        "or": float(np.exp(log_or)),
        "li": float(np.exp(log_or - z * se)),
        "ls": float(np.exp(log_or + z * se)),
    }


def _tabla(df: pd.DataFrame, expuesto: pd.Series, y: str) -> tuple[float, float, float, float]:
    e = expuesto.astype(bool).to_numpy()
    o = df[y].astype(bool).to_numpy()
    return (
        float((e & o).sum()),
        float((e & ~o).sum()),
        float((~e & o).sum()),
        float((~e & ~o).sum()),
    )


def or_crudo(df: pd.DataFrame, expuesto: pd.Series, y: str) -> dict:
    """OR crudo del indicador booleano `expuesto` sobre el desenlace binario `y`."""
    a, b, c, d = _tabla(df, expuesto, y)
    return odds_ratio_2x2(a, b, c, d) | {"n": len(df), "eventos": int(a + c)}


def mantel_haenszel_or(
    df: pd.DataFrame, expuesto: pd.Series, y: str, estrato: str, z: float = Z95
) -> dict:
    """OR de Mantel-Haenszel estratificado, con IC de Robins-Breslow-Greenland.

    Los estratos sin variación en la exposición o en el desenlace no aportan información y se omiten.
    """
    t = pd.DataFrame(
        {
            "e": expuesto.astype(bool).to_numpy(),
            "o": df[y].astype(bool).to_numpy(),
            "s": df[estrato].to_numpy(),
        }
    )
    t = t.assign(
        a=t["e"] & t["o"], b=t["e"] & ~t["o"], c=~t["e"] & t["o"], d=~t["e"] & ~t["o"]
    )
    g = t.groupby("s")[["a", "b", "c", "d"]].sum().astype(float)
    g = g[((g["a"] + g["b"]) > 0) & ((g["c"] + g["d"]) > 0) & ((g["a"] + g["c"]) > 0)]
    n = g.sum(axis=1)
    a, b, c, d = g["a"], g["b"], g["c"], g["d"]
    r = a * d / n
    s = b * c / n
    R, S = r.sum(), s.sum()
    if R == 0 or S == 0:
        return {"or": np.nan, "li": np.nan, "ls": np.nan, "estratos": len(g)}
    or_mh = R / S
    p = (a + d) / n
    q = (b + c) / n
    var = (
        (p * r).sum() / (2 * R**2)
        + (p * s + q * r).sum() / (2 * R * S)
        + (q * s).sum() / (2 * S**2)
    )
    se = np.sqrt(var)
    return {
        "or": float(or_mh),
        "li": float(np.exp(np.log(or_mh) - z * se)),
        "ls": float(np.exp(np.log(or_mh) + z * se)),
        "estratos": len(g),
        "n": int(n.sum()),
        "eventos": int((a + c).sum()),
    }


def sensibilidad_cinturon(
    df: pd.DataFrame, y: str, estrato: str = "ID_ENTIDAD", buen_registro: list[str] | None = None
) -> pd.DataFrame:
    """Tabla de sensibilidad del OR de "No usa cinturón" vs "Sí".

    Filas: crudo con registro, MH por estrato, estados con buen registro (si se dan) y las dos cotas
    extremas al asignar todo "Se ignora" a "Sí" o a "No".
    """
    reg = df[df["CINTURON"].isin(["Sí", "No"])]
    filas = {
        "Registrado (crudo)": or_crudo(reg, reg["CINTURON"].eq("No"), y),
        "Registrado (MH por entidad)": mantel_haenszel_or(reg, reg["CINTURON"].eq("No"), y, estrato),
    }
    if buen_registro:
        br = reg[reg[estrato].isin(buen_registro)]
        filas["Estados con buen registro (MH)"] = mantel_haenszel_or(
            br, br["CINTURON"].eq("No"), y, estrato
        )
    filas["Cota: Se ignora → Sí"] = or_crudo(df, df["CINTURON"].eq("No"), y)
    filas["Cota: Se ignora → No"] = or_crudo(df, df["CINTURON"].ne("Sí"), y)
    return pd.DataFrame(filas).T[["or", "li", "ls", "n", "eventos"]]
