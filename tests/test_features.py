import pytest

from cinturon.features import (
    CONSTANTES,
    FUGA,
    OBJETIVOS,
    add_targets,
    es_fuga,
    features_de,
    matriz,
    preparar,
    solo_cinturon_registrado,
)


@pytest.mark.parametrize("objetivo", OBJETIVOS)
def test_sin_columnas_con_fuga(datos, objetivo):
    """Falla si una columna de víctimas, CLASACC o una constante se usa como variable explicativa."""
    X = matriz(preparar(datos), objetivo)
    prohibidas = set(FUGA) | set(CONSTANTES)
    assert not prohibidas & set(X.columns)
    assert not [c for c in X.columns if es_fuga(c)]
    assert not set(OBJETIVOS) & set(X.columns)


@pytest.mark.parametrize("col", FUGA + CONSTANTES + ["PASAHERIDO", "NEMUERTO"])
def test_es_fuga_detecta(col):
    assert es_fuga(col)


def test_matriz_rechaza_fuga(datos, monkeypatch):
    import cinturon.features as f

    monkeypatch.setattr(f, "features_de", lambda y: (["TIPACCID", "CLASACC"], []))
    with pytest.raises(ValueError, match="fuga"):
        f.matriz(preparar(datos), "lesion_conductor")


def test_poblacion_sin_moto_ni_bici(datos):
    df = preparar(datos)
    assert len(df) < len(datos)
    assert (df["MOTOCICLET"] == 0).all() and (df["BICICLETA"] == 0).all()


def test_objetivos(datos):
    df = add_targets(datos)
    assert (df["lesion_conductor"] == ((df["CONDHERIDO"] + df["CONDMUERTO"]) > 0)).all()
    assert (df["muerte_conductor"] == (df["CONDMUERTO"] > 0)).all()


def test_modelo_b_solo_si_no(datos):
    b = solo_cinturon_registrado(preparar(datos))
    assert set(b["CINTURON"]) == {"Sí", "No"}


@pytest.mark.parametrize("objetivo", OBJETIVOS)
def test_variables_sin_nulos(datos, objetivo):
    cat, _ = features_de(objetivo)
    X = matriz(preparar(datos), objetivo)
    assert not X[cat].isna().any().any()
