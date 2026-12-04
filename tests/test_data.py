import pytest

from cinturon.data import DatosDistintos, verificar_csv

ESPERADOS = {"2023": "a" * 64}


def test_mismos_datos():
    verificar_csv({"2023": "a" * 64, "2024": "c" * 64}, ESPERADOS)  # un año nuevo no importa


def test_datos_revisados_falla():
    with pytest.raises(DatosDistintos, match="2023"):
        verificar_csv({"2023": "b" * 64}, ESPERADOS)


def test_datos_revisados_no_estricto_solo_avisa(caplog):
    verificar_csv({"2023": "b" * 64}, ESPERADOS, estricto=False)
    assert "INEGI revisó" in caplog.text


def test_anio_ausente_falla():
    with pytest.raises(DatosDistintos):
        verificar_csv({}, ESPERADOS)
