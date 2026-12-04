import pytest
from fastapi.testclient import TestClient

from cinturon import api
from cinturon.config import Config
from cinturon.train import entrenar

EJEMPLO = {
    "TIPACCID": "Salida del camino", "URBANA": "Sin accidente en esta zona",
    "SUBURBANA": "Accidente en carretera estatal", "SEXO": "Hombre", "ALIENTO": "Sí",
    "CINTURON": "No", "ID_EDAD": 22, "ID_HORA": 3, "DIASEMANA": "Sábado", "MES": 6,
    "ID_ENTIDAD": "21", "AUTOMOVIL": 1,
}


@pytest.fixture(scope="module")
def cliente(tmp_path_factory, request):
    from conftest import datos_sinteticos

    raiz = tmp_path_factory.mktemp("proyecto")
    cfg = Config(
        url="", years=[2023], raw_dir=raiz / "raw", processed_path=raiz / "atus.parquet",
        seed=0, test_size=0.3, hgb={"max_iter": 20}, permutation_repeats=1,
        permutation_sample=500, models_dir=raiz / "models", reports_dir=raiz / "reports",
    )
    entrenar(cfg, datos_sinteticos(n=4000, seed=1))
    api.ESTADO.clear()
    api.ESTADO.update(api.cargar(cfg.models_dir, cfg.reports_dir))
    api.ESTADO.update(monitoreo_dir=raiz / "monitoreo", umbral_desvio=0.5)
    yield TestClient(api.app)  # sin `with`: no corre el lifespan, se usa el estado de arriba
    api.ESTADO.clear()


def test_health(cliente):
    r = cliente.get("/health")
    assert r.status_code == 200 and r.json()["modelos_cargados"]


def test_predict(cliente):
    r = cliente.post("/predict", json=EJEMPLO)
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0 < body["p_muerte"] < 1 and 0 < body["p_lesion"] < 1
    assert set(body["modelos"]) == {"lesion_conductor", "muerte_conductor"}


def test_predict_lote(cliente):
    r = cliente.post("/predict/lote", json=[EJEMPLO, EJEMPLO | {"CINTURON": "Sí", "ID_EDAD": None}])
    assert r.status_code == 200 and len(r.json()) == 2


def test_rechaza_motocicleta(cliente):
    r = cliente.post("/predict", json=EJEMPLO | {"MOTOCICLET": 1})
    assert r.status_code == 422


def test_rechaza_entidad_invalida(cliente):
    assert cliente.post("/predict", json=EJEMPLO | {"ID_ENTIDAD": "40"}).status_code == 422


def test_factores_y_modelo(cliente):
    r = cliente.get("/factores", params={"objetivo": "muerte_conductor"})
    assert r.status_code == 200
    assert any(f["termino"] == "CINTURON[No]" for f in r.json()["odds_ratios"])
    assert cliente.get("/modelo").status_code == 200


def test_sin_modelos_503(tmp_path):
    estado = api.cargar(tmp_path, tmp_path)
    assert "modelos" not in estado
    guardado = dict(api.ESTADO)
    api.ESTADO.clear()
    api.ESTADO.update(estado)
    try:
        assert TestClient(api.app).post("/predict", json=EJEMPLO).status_code == 503
    finally:
        api.ESTADO.clear()
        api.ESTADO.update(guardado)


def test_ejemplo_del_esquema_valido():
    ejemplo = api.Accidente.model_config["json_schema_extra"]["examples"][0]
    assert api.Accidente(**ejemplo)


def test_monitoreo_registra_por_origen(cliente):
    antes = cliente.get("/monitoreo").json()["por_origen"]
    n_api = antes.get("api", {}).get("n", 0)
    n_sim = antes.get("simulador", {}).get("n", 0)
    assert cliente.post("/predict", json=EJEMPLO).status_code == 200
    r = cliente.post("/predict/lote", json=[EJEMPLO, EJEMPLO], headers={"X-Origen": "simulador"})
    assert r.status_code == 200
    m = cliente.get("/monitoreo").json()
    assert m["por_origen"]["api"]["n"] == n_api + 1
    assert m["por_origen"]["simulador"]["n"] == n_sim + 2
    lesion = m["por_origen"]["api"]["lesion_conductor"]
    assert {"media_servida", "media_prueba", "tasa_base_prueba", "alerta"} <= set(lesion)
    assert m["por_origen"]["api"]["proporcion_se_ignora"]["CINTURON"] == 0


def test_monitoreo_origen_invalido(cliente):
    r = cliente.post("/predict", json=EJEMPLO, headers={"X-Origen": "no valido!"})
    assert r.status_code == 422


def test_monitoreo_sin_registros(tmp_path):
    from cinturon import monitoreo

    assert monitoreo.leer(tmp_path) == []
    assert monitoreo.resumen([], {}, 0.5)["n_total"] == 0


def test_monitoreo_alerta_por_desvio():
    from cinturon import monitoreo

    base = {"ts": "2026-01-01T00:00:00+00:00", "origen": "api", "latencia_ms": 1.0,
            "CINTURON": "Se ignora", "ALIENTO": "No", "p_muerte": 0.004}
    ref = {"lesion_conductor": {"prob_media": 0.06, "tasa_base": 0.058},
           "muerte_conductor": {"prob_media": 0.004, "tasa_base": 0.0037}}
    res = monitoreo.resumen([base | {"p_lesion": 0.30}] * 3, ref, 0.5, 3)["por_origen"]["api"]
    assert res["lesion_conductor"]["alerta"] and not res["muerte_conductor"]["alerta"]
    pocos = monitoreo.resumen([base | {"p_lesion": 0.30}] * 2, ref, 0.5, 3)["por_origen"]["api"]
    assert not pocos["lesion_conductor"]["alerta"]  # muestra demasiado chica para alertar
    assert res["proporcion_se_ignora"] == {"CINTURON": 1.0, "ALIENTO": 0.0}


def test_monitoreo_falla_de_escritura_no_rompe_prediccion(cliente, tmp_path):
    bloqueado = tmp_path / "archivo"
    bloqueado.write_text("no es carpeta")
    guardado = api.ESTADO["monitoreo_dir"]
    api.ESTADO["monitoreo_dir"] = bloqueado / "sub"
    try:
        assert cliente.post("/predict", json=EJEMPLO).status_code == 200
    finally:
        api.ESTADO["monitoreo_dir"] = guardado
