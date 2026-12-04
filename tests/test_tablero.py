"""Dashboard: construcción de datos por año, agregaciones y callbacks."""

from __future__ import annotations

import importlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import pytest
from conftest import datos_sinteticos

from cinturon.data import DatosDistintos
from cinturon.features import ENTIDADES
from cinturon.tablero import agregados as ag
from cinturon.tablero import datos as td
from cinturon.tablero import simulador as sim
from cinturon.tablero.graficas import geojson

ANIOS = [2022, 2023]


def _zip_sintetico(ruta: Path) -> Path:
    """ZIP con la misma estructura que el de INEGI (CSV por año, filas terminadas en coma)."""
    z = ruta / "atus_anual_csv.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for i, anio in enumerate(ANIOS):
            df = datos_sinteticos(n=2000, seed=i).assign(ANIO=anio)
            csv = df.to_csv(index=False, lineterminator=",\n")
            zf.writestr(f"conjunto_de_datos/atus_anual_{anio}.csv", csv)
    return z


@pytest.fixture(scope="module")
def tablero_dir(tmp_path_factory) -> Path:
    raiz = tmp_path_factory.mktemp("tablero")
    destino = raiz / "tablero"
    hashes, filas = td.construir(_zip_sintetico(raiz), ANIOS, destino)
    (destino / "meta.json").write_text(json.dumps({"sha256_csv": hashes, "filas": filas}))
    return destino


@pytest.fixture(scope="module")
def df(tablero_dir) -> pd.DataFrame:
    return pd.read_parquet(tablero_dir / "atus_2023.parquet")


# --- Datos -----------------------------------------------------------------------------------
def test_un_parquet_por_anio_y_cubo(tablero_dir):
    meta = json.loads((tablero_dir / "meta.json").read_text())
    assert ag.anios_disponibles(tablero_dir) == ANIOS
    assert set(meta["sha256_csv"]) == {str(a) for a in ANIOS}
    cubo = pd.read_parquet(tablero_dir / "tendencias.parquet")
    for anio in ANIOS:
        d = pd.read_parquet(tablero_dir / f"atus_{anio}.parquet")
        assert len(d) == meta["filas"][str(anio)] > 0
        assert (d["anio"] == anio).all()
        sub = cubo[cubo["anio"] == anio]
        assert sub["n"].sum() == len(d)
        assert sub["lesiones"].sum() == d["lesion_conductor"].sum()
        assert sub["muertes"].sum() == d["muerte_conductor"].sum()


def test_sin_columnas_de_victimas(df):
    assert not [c for c in df.columns if c.startswith(("PASA", "PEAT", "CICL", "NE", "COND"))]


def test_verificar_solo_anios_del_modelo(caplog):
    hashes = {"2022": "a" * 64, "2023": "b" * 64}
    td.verificar(hashes, {"2023": "b" * 64})
    td.verificar(hashes, {"2019": "c" * 64, "2023": "b" * 64})  # 2019 fuera del dashboard
    assert "2019" in caplog.text
    with pytest.raises(DatosDistintos):
        td.verificar(hashes, {"2023": "x" * 64})


# --- Agregaciones ----------------------------------------------------------------------------
def test_tasas_con_ic(df):
    g = ag.tasas(df, "TIPACCID", "lesion_conductor")
    assert g["n"].sum() == len(df)
    assert (g["li"] <= g["tasa"]).all() and (g["tasa"] <= g["ls"]).all()
    np.testing.assert_allclose(g["tasa"], g["eventos"] / g["n"])


def test_orden_natural(df):
    g = ag.tasas(df, "CINTURON", "lesion_conductor")
    assert list(g["CINTURON"]) == ["Sí", "No", "Se ignora"]


def test_por_entidad_tiene_las_32(df):
    ent = ag.por_entidad(df[df["ID_ENTIDAD"] != "09"], "muerte_conductor")
    assert list(ent["ID_ENTIDAD"]) == list(ENTIDADES)
    assert ent.loc[ent["ID_ENTIDAD"] == "09", "n"].item() == 0
    assert ent["pct_ignora"].dropna().between(0, 1).all()


def test_filtrar(df):
    f = ag.filtrar(df, entidades=["09", "21"], zona="Urbana", sexo="Mujer")
    assert set(f["ID_ENTIDAD"]) <= {"09", "21"}
    assert (f["zona_grupo"] == "Urbana").all() and (f["SEXO"] == "Mujer").all()
    assert len(ag.filtrar(df)) == len(df)


def test_kpis_y_or_cinturon(df):
    k = ag.kpis(df)
    assert k["n"] == len(df)
    assert 0 < k["pct_cinturon_registrado"] < 1
    ors = ag.or_cinturon(df, "lesion_conductor")
    # En los datos sintéticos "No" duplica el riesgo.
    crudo = ors[ors["estimacion"] == "Crudo (registrados)"].iloc[0]
    assert crudo["or"] > 1 and crudo["li"] < crudo["or"] < crudo["ls"]


def test_ignora_por_desenlace(df):
    g = ag.ignora_por_desenlace(df)
    assert g["n"].sum() == len(df)
    assert g["desenlace"].iloc[0] == "Ileso"


def test_tendencia(tablero_dir):
    cubo = pd.read_parquet(tablero_dir / "tendencias.parquet")
    g = ag.tendencia(cubo, "lesion_conductor")
    assert list(g["anio"]) == ANIOS
    por = ag.tendencia(cubo, "lesion_conductor", "CINTURON", entidades=["09"])
    assert set(por["CINTURON"]) <= {"Sí", "No", "Se ignora"}
    ign = ag.tendencia_ignora(cubo)
    assert ign["tasa"].between(0, 1).all()


def test_geojson_coincide_con_entidades():
    claves = [f["properties"]["CVE_ENT"] for f in geojson()["features"]]
    assert sorted(claves) == sorted(ENTIDADES)


# --- App -------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def app(tablero_dir):
    mp = pytest.MonkeyPatch()
    mp.setenv("CINTURON_TABLERO_DIR", str(tablero_dir))
    ag.cargar_anio.cache_clear()
    ag.cargar_tendencias.cache_clear()
    import cinturon.tablero.app as modulo

    yield importlib.reload(modulo)
    mp.undo()
    ag.cargar_anio.cache_clear()
    ag.cargar_tendencias.cache_clear()


def _figuras(salida) -> list[go.Figure]:
    return [x for x in salida if isinstance(x, go.Figure)]


@pytest.mark.parametrize("y", ["lesion_conductor", "muerte_conductor"])
@pytest.mark.parametrize("entidades", [None, ["09"]])
def test_callbacks(app, y, entidades):
    assert app.ANIOS == ANIOS
    assert app.layout() is not None
    filtros = (2023, y, entidades, None, None)
    kpis, resumen, *resto = app.cb_panorama(*filtros)
    assert "2023" in resumen and len(kpis) == 4
    assert len(_figuras(resto)) == 1
    assert len(_figuras(app.cb_mapa(*filtros, "tasa"))) == 2
    assert len(_figuras(app.cb_factores(*filtros, "buen"))) == 7
    assert len(_figuras(app.cb_cinturon(*filtros))) == 4
    assert len(_figuras(app.cb_tendencias(*filtros, ["Volcadura"]))) == 6
    opciones, variable = app.cb_variables_or(y, None)
    assert variable == "ALIENTO"
    assert not {"entidad", "mes"} & {o["value"] for o in opciones}
    assert len(_figuras(app.cb_modelo(y))) == 1
    for o in opciones:
        assert len(_figuras(app.cb_ajustado(y, o["value"]))) == 2


def test_callback_simulador(app):
    valores = [sim.DEFECTO[k] for k in app.ENTRADAS_SIM]
    tiles, fig, _ = app.cb_simulador("lesion_conductor", *valores)
    assert len(tiles) == 2 and isinstance(fig, go.Figure)


def test_clic_en_mapa_alterna_entidad(app):
    assert app.cb_clic_mapa({"points": [{"location": "09"}]}, ["21"]) == ["21", "09"]
    assert app.cb_clic_mapa({"points": [{"location": "09"}]}, ["21", "09"]) == ["21"]


# --- Crudo vs ajustado -----------------------------------------------------------------------
def test_or_crudo_niveles_a_mano(df):
    ref = ag.referencia(df, "ALIENTO")
    assert ref == "No"
    r = ag.or_crudo_niveles(df, "ALIENTO", "lesion_conductor", ["Sí", "No"]).set_index("nivel")
    assert r.loc["No", "or_crudo"] == pytest.approx(1.0)
    sub = df[df["ALIENTO"].isin(["Sí", "No"])]
    e, o = sub["ALIENTO"].eq("Sí"), sub["lesion_conductor"].eq(1)
    a, b, c, d = (e & o).sum(), (e & ~o).sum(), (~e & o).sum(), (~e & ~o).sum()
    assert r.loc["Sí", "or_crudo"] == pytest.approx(a * d / (b * c))


def test_crudo_vs_ajustado_una_fila_por_nivel(df):
    ors = ag.cargar_reportes()["odds_ratios"]
    for y, v in [
        ("lesion_conductor", "TIPACCID"),
        ("muerte_conductor", "edad_grupo"),
        ("lesion_conductor", "hay_camion"),
    ]:
        cva = ag.crudo_vs_ajustado(df, ors, v, y)
        modelo = ors[(ors["objetivo"] == y) & (ors["modelo"] == "A") & (ors["variable"] == v)]
        assert len(cva) == len(modelo) > 0
        assert (cva["li_aj"] <= cva["or_aj"]).all() and (cva["or_aj"] <= cva["ls_aj"]).all()


def test_factores_clave_sin_niveles_de_registro(df):
    ors = ag.cargar_reportes()["odds_ratios"]
    clave = ag.factores_clave(df, ors, "muerte_conductor")
    assert not clave.empty
    assert not clave["nivel"].isin(["Se ignora", "Sin dato"]).any()
    assert not clave["variable"].isin(ag.NO_COMPARABLES).any()
    assert ((clave["li_aj"] > 1) | (clave["ls_aj"] < 1)).all()


# --- Simulador -------------------------------------------------------------------------------
def test_simulador_igual_que_api():
    from cinturon import api

    assert sim.disponible()
    acc = sim.escenario(
        {
            "TIPACCID": "Volcadura",
            "zona": "Carretera estatal",
            "ALIENTO": "Sí",
            "CINTURON": "No",
            "ID_EDAD": 22,
            "ID_HORA": 3,
            "otro": sim.NINGUNO,
        }
    )
    assert acc.SUBURBANA == "Accidente en carretera estatal" and acc.AUTOMOVIL == 1
    p = sim.predecir([acc]).iloc[0]
    api.ESTADO.update(sim.estado())
    try:
        esperado = api._predecir([acc])[0]
    finally:
        api.ESTADO.clear()
    assert p["p_lesion"] == pytest.approx(esperado.p_lesion)
    assert p["p_muerte"] == pytest.approx(esperado.p_muerte)
    assert 0 < p["p_muerte"] < 1 and 0 < p["p_lesion"] < 1


def test_variantes():
    var = sim.variantes({"CINTURON": "Sí", "ALIENTO": "No", "ID_HORA": 3, "ID_EDAD": 22})
    assert var["escenario"].iloc[0] == "Tu escenario" and var["base"].sum() == 1
    assert {"Sin cinturón", "Con alcohol", "De día (14 h)", "Conductor de 40 años"} <= set(
        var["escenario"]
    )
    assert "Con cinturón" not in set(var["escenario"])
    assert var[["p_lesion", "p_muerte"]].stack().between(0, 1).all()


def test_entidad_desconocida_falla():
    with pytest.raises(ValueError):
        sim.escenario({"ID_ENTIDAD": "99"})


# --- Simulador vía la API (HTTP) -------------------------------------------------------------
class _SesionPrueba:
    """Sustituye la sesión de requests: manda las peticiones a la app FastAPI en proceso."""

    def __init__(self, cliente):
        self.cliente = cliente
        self.peticiones: list[str] = []

    def get(self, url, timeout=None):
        self.peticiones.append(f"GET {url}")
        return self.cliente.get(url)

    def post(self, url, json=None, headers=None, timeout=None):
        self.peticiones.append(f"POST {url}")
        self.headers = headers
        return self.cliente.post(url, json=json, headers=headers)


@pytest.fixture
def api_en_proceso(monkeypatch):
    from fastapi.testclient import TestClient

    from cinturon import api

    api.ESTADO.clear()
    api.ESTADO.update(sim.estado())
    sesion = _SesionPrueba(TestClient(api.app, base_url="http://api-prueba"))
    monkeypatch.setenv("CINTURON_API_URL", "http://api-prueba")
    monkeypatch.setattr(sim, "_SESION", sesion)
    sim._SALUD.update(t=0.0, url=None, info=None)
    yield sesion
    api.ESTADO.clear()
    sim._SALUD.update(t=0.0, url=None, info=None)


def test_simulador_usa_la_api(api_en_proceso):
    form = {"TIPACCID": "Volcadura", "ALIENTO": "Sí", "CINTURON": "No", "ID_HORA": 3}
    var = sim.variantes(form)
    assert var.attrs["fuente"] == "API"
    assert api_en_proceso.peticiones == ["POST http://api-prueba/predict/lote"]  # una sola petición
    assert api_en_proceso.headers == {"X-Origen": "simulador"}  # el monitoreo lo separa
    local = sim._predecir_local([sim.escenario(form)]).iloc[0]
    assert var["p_lesion"].iloc[0] == pytest.approx(local["p_lesion"])
    assert var["p_muerte"].iloc[0] == pytest.approx(local["p_muerte"])
    info = sim.info_api()
    assert info["ok"] and info["url"] == "http://api-prueba"


def test_simulador_sin_api_usa_local(monkeypatch):
    monkeypatch.setenv("CINTURON_API_URL", "http://127.0.0.1:9")  # puerto cerrado
    sim._SALUD.update(t=0.0, url=None, info=None)
    var = sim.variantes({})
    assert var.attrs["fuente"] == "local"
    assert var[["p_lesion", "p_muerte"]].stack().between(0, 1).all()
    assert not sim.info_api()["ok"]


def test_callback_muestra_la_fuente(app, api_en_proceso):
    valores = [sim.DEFECTO[k] for k in app.ENTRADAS_SIM]
    *_, fuente = app.cb_simulador("lesion_conductor", *valores)
    assert "Inferencia: API" in str(fuente)
