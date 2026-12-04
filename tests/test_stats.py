import numpy as np
import pandas as pd
import pytest

from cinturon.stats import mantel_haenszel_or, odds_ratio_2x2, wilson


def tabla(estrato, a, b, c, d):
    """Filas individuales a partir de una tabla 2x2 (e=expuesto, y=desenlace)."""
    filas = [(1, 1)] * a + [(1, 0)] * b + [(0, 1)] * c + [(0, 0)] * d
    return pd.DataFrame(filas, columns=["e", "y"]).assign(s=estrato)


def test_or_2x2():
    r = odds_ratio_2x2(20, 80, 10, 90)
    assert r["or"] == pytest.approx(20 * 90 / (80 * 10))
    assert r["li"] < r["or"] < r["ls"]


def test_mantel_haenszel_a_mano():
    df = pd.concat([tabla("A", 10, 40, 5, 45), tabla("B", 30, 20, 20, 30)], ignore_index=True)
    r = mantel_haenszel_or(df, df["e"], "y", "s")
    # MH = sum(a*d/n) / sum(b*c/n) = (10*45/100 + 30*30/100) / (40*5/100 + 20*20/100)
    assert r["or"] == pytest.approx((4.5 + 9.0) / (2.0 + 4.0))
    assert r["li"] < r["or"] < r["ls"]
    assert r["estratos"] == 2


def test_mantel_haenszel_omite_estrato_sin_variacion():
    df = pd.concat([tabla("A", 10, 40, 5, 45), tabla("C", 0, 0, 3, 50)], ignore_index=True)
    r = mantel_haenszel_or(df, df["e"], "y", "s")
    assert r["estratos"] == 1
    assert r["or"] == pytest.approx(10 * 45 / (40 * 5))


def test_wilson():
    p, li, ls = wilson(np.array([5]), np.array([100]))
    assert p[0] == pytest.approx(0.05)
    assert 0 < li[0] < 0.05 < ls[0] < 0.12
