"""Pruebas de la página: que dibuje, que tenga los interruptores y que apaguen.

Se usa `AppTest`, el banco de pruebas de Streamlit, que corre la app en proceso
sin navegador. `AppTest` no captura los `st.pyplot` (las figuras se prueban
aparte, en `test_artefactos.py`), así que aquí se comprueba la estructura: las
métricas, los interruptores, los paneles y las tablas comparativas.
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

from nucleo import catalogo  # noqa: E402

RUTA_APP = Path(__file__).resolve().parent.parent / "app.py"

pytestmark = pytest.mark.skipif(
    bool(catalogo.faltantes()),
    reason=f"faltan modelos entrenados: {', '.join(catalogo.faltantes())}",
)


@pytest.fixture(scope="module")
def app():
    instancia = AppTest.from_file(str(RUTA_APP), default_timeout=600)
    instancia.run()
    return instancia


def _interruptor(at, clave: str):
    for interruptor in at.toggle:
        if interruptor.key == f"on_{clave}":
            return interruptor
    raise AssertionError(f"no existe el interruptor de {clave}")


def _encender(at, clave: str):
    if not _interruptor(at, clave).value:
        _interruptor(at, clave).set_value(True).run()


def _predicciones(at) -> int:
    return len([metrica for metrica in at.metric if metrica.label == "Predicción"])


def test_la_pagina_dibuja_sin_excepciones(app):
    assert app.exception == []


def test_hay_un_interruptor_por_red(app):
    claves = {interruptor.key for interruptor in app.toggle}
    esperadas = {f"on_{red.clave}" for red in catalogo.REDES}
    assert claves == esperadas
    assert all(interruptor.value for interruptor in app.toggle)


def test_las_tres_familias_estan_en_pestanas(app):
    if not hasattr(app, "tabs"):
        pytest.skip("esta versión de AppTest no expone las pestañas")
    etiquetas = [pestana.label for pestana in app.tabs]
    assert etiquetas == ["Dígitos", "Regresión", "Series de tiempo"]


def test_la_entrada_por_defecto_es_el_lienzo():
    """El lienzo es lo primero que aparece: la página abre lista para dibujar."""
    at = AppTest.from_file(str(RUTA_APP), default_timeout=600).run()

    origenes = [radio for radio in at.radio if radio.key == "dig_origen"]
    assert len(origenes) == 1
    assert origenes[0].value == "Dibujo propio"
    assert origenes[0].options == ["Dibujo propio", "Muestra de MNIST", "Imagen propia"]
    # sin trazo todavía, el panel usa una muestra de relleno y lo avisa
    assert "Dibuja en el lienzo para reemplazar la muestra de relleno." in [
        info.value for info in at.info
    ]
    assert at.exception == []


def test_el_lienzo_esta_disponible():
    import streamlit_drawable_canvas  # noqa: F401 - debe estar instalado

    requisitos = (RUTA_APP.parent / "requirements.txt").read_text(encoding="utf-8")
    assert "streamlit-drawable-canvas" in requisitos


def test_cada_red_activa_aporta_su_prediccion(app):
    """Dos de dígitos y dos de regresión: cuatro paneles con 'Predicción'."""
    assert _predicciones(app) == 4
    etiquetas = [metrica.label for metrica in app.metric]
    assert "Confianza" in etiquetas
    assert "Exactitud" in etiquetas
    assert "MSE en esta ventana" in etiquetas


def test_apagar_una_red_la_saca_de_la_comparacion(app):
    _encender(app, "convolucional")
    antes = _predicciones(app)

    try:
        _interruptor(app, "convolucional").set_value(False).run()
        assert app.exception == []
        assert _interruptor(app, "convolucional").value is False
        assert "Red desactivada." in [info.value for info in app.info]
        assert _predicciones(app) == antes - 1
    finally:
        _encender(app, "convolucional")

    assert _predicciones(app) == antes


def test_la_tabla_de_digitos_compara_las_dos_redes(app):
    _encender(app, "densa")
    _encender(app, "convolucional")

    columnas = {columna for tabla in app.dataframe for columna in tabla.value.columns}
    assert "Dígito" in columnas
    assert "Exactitud en prueba" in columnas
    assert "¿Acierta?" in columnas


def test_la_tabla_de_series_compara_las_cuatro_redes(app):
    columnas = {columna for tabla in app.dataframe for columna in tabla.value.columns}
    assert "MSE en esta ventana" in columnas
    assert "MSE en prueba" in columnas


def test_cambiar_de_muestra_cambia_la_entrada(app):
    """Cambia el origen a MNIST y mueve el deslizador de muestras."""
    origen = [radio for radio in app.radio if radio.key == "dig_origen"][0]
    origen.set_value("Muestra de MNIST").run()
    assert app.exception == []

    deslizador = [s for s in app.slider if s.key == "dig_indice"][0]
    deslizador.set_value(7).run()
    assert app.exception == []
    assert [s for s in app.slider if s.key == "dig_indice"][0].value == 7
    assert _predicciones(app) == 4
