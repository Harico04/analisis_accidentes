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
