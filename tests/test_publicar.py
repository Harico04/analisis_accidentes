import json

import pytest

from cinturon.config import Config
from cinturon.publicar import ArtefactoInvalido, publicar, verificar

SHA_ZIP = "a" * 64
SHA_CSV = {"2023": "b" * 64}


@pytest.fixture
def entrenamiento(tmp_path):
    """Salidas mínimas de un entrenamiento: modelos, reportes y metadatos de los datos."""
    cfg = Config(
        url="https://ejemplo/atus.zip", years=[2023], raw_dir=tmp_path / "data/raw",
        processed_path=tmp_path / "data/processed/atus.parquet", seed=0, test_size=0.2, hgb={},
        permutation_repeats=1, permutation_sample=10, models_dir=tmp_path / "models",
        reports_dir=tmp_path / "reports",
    )
    for d in (cfg.models_dir, cfg.reports_dir, cfg.processed_path.parent):
        d.mkdir(parents=True)
    (cfg.models_dir / "A_lesion.joblib").write_bytes(b"modelo")
    (cfg.models_dir / "manifest.json").write_text(json.dumps({
        "modelos": {"A_lesion": {"archivo": "A_lesion.joblib"}},
        "servidos": {"lesion_conductor": "A_lesion"},
        "datos": {"sha256": SHA_ZIP}, "sklearn": "1.0",
    }))
    (cfg.reports_dir / "metricas.json").write_text("{}")
    cfg.processed_path.write_bytes(b"parquet")
    cfg.processed_path.with_suffix(".json").write_text(json.dumps({
        "source": cfg.url, "sha256": SHA_ZIP, "sha256_csv": SHA_CSV, "years": [2023], "rows": 1,
    }))
    return cfg, tmp_path / "artefactos"


def test_publica_y_verifica(entrenamiento):
    cfg, destino = entrenamiento
    d = publicar("v1", cfg, destino=destino)
    info = verificar(d)
    assert info["version"] == "v1" and info["sha256_csv"] == SHA_CSV
    assert json.loads((d / "modelos/manifest.json").read_text())["version"] == "v1"


def test_no_publica_datos(entrenamiento):
    cfg, destino = entrenamiento
    d = publicar("v1", cfg, destino=destino)
    archivos = {p.name for p in d.rglob("*")}
    assert "atus.parquet" not in archivos and "atus.json" not in archivos
    assert not (d / "datos").exists()


def test_no_sobrescribe_sin_forzar(entrenamiento):
    cfg, destino = entrenamiento
    publicar("v1", cfg, destino=destino)
    with pytest.raises(FileExistsError):
        publicar("v1", cfg, destino=destino)
    publicar("v1", cfg, destino=destino, forzar=True)


@pytest.mark.parametrize("accion", ["corromper", "borrar"])
def test_verificar_detecta_cambios(entrenamiento, accion):
    cfg, destino = entrenamiento
    d = publicar("v1", cfg, destino=destino)
    modelo = d / "modelos/A_lesion.joblib"
    if accion == "corromper":
        modelo.write_bytes(b"otro modelo")
    else:
        modelo.unlink()
    with pytest.raises(ArtefactoInvalido):
        verificar(d)


def test_rechaza_modelos_de_otros_datos(entrenamiento):
    cfg, destino = entrenamiento
    meta = cfg.processed_path.with_suffix(".json")
    meta.write_text(json.dumps(json.loads(meta.read_text()) | {"sha256": "c" * 64}))
    with pytest.raises(ValueError, match="otros datos"):
        publicar("v1", cfg, destino=destino)
