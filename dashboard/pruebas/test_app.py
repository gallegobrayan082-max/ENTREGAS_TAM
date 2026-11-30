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

ORIGENES = ["Dibujo propio", "Muestra de MNIST", "Imagen propia"]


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


def _encender(at, clave: str) -> None:
    if not _interruptor(at, clave).value:
        _interruptor(at, clave).set_value(True).run()


def _etiquetas(at) -> list[str]:
    return [metrica.label for metrica in at.metric]


def _tabla(at, columna: str):
    """La tabla comparativa que tiene esa columna, o `None` si no se dibujó."""
    for tabla in at.dataframe:
        if columna in tabla.value.columns:
            return tabla.value
    return None


def test_la_pagina_dibuja_sin_excepciones(app):
    assert app.exception == []


def test_hay_un_interruptor_por_red(app):
    claves = {interruptor.key for interruptor in app.toggle}
    assert claves == {f"on_{red.clave}" for red in catalogo.REDES}
    assert all(interruptor.value for interruptor in app.toggle)


def test_las_tres_familias_estan_en_pestanas(app):
    if not hasattr(app, "tabs"):
        pytest.skip("esta versión de AppTest no expone las pestañas")
    assert [pestana.label for pestana in app.tabs] == [
        "Dígitos",
        "Regresión",
        "Series de tiempo",
    ]


def test_la_entrada_por_defecto_es_el_lienzo():
    """El lienzo es lo primero que aparece: la página abre lista para dibujar."""
    at = AppTest.from_file(str(RUTA_APP), default_timeout=600).run()

    origenes = [radio for radio in at.radio if radio.key == "dig_origen"]
    assert len(origenes) == 1
    assert origenes[0].value == "Dibujo propio"
    assert origenes[0].options == ORIGENES
    assert (
        "Dibuja en el lienzo. Si escribes **34**, cada red lee un 3 y un 4."
        in [info.value for info in at.info]
    )
    assert at.exception == []


def test_el_lienzo_esta_disponible():
    import streamlit_drawable_canvas  # noqa: F401 - debe estar instalado

    requisitos = (RUTA_APP.parent / "requirements.txt").read_text(encoding="utf-8")
    assert "streamlit-drawable-canvas" in requisitos


def test_cada_red_activa_aporta_su_lectura(app):
    """Dos paneles de dígitos, dos de regresión y cuatro de series."""
    etiquetas = _etiquetas(app)
    assert etiquetas.count("Números leídos") == 2
    assert etiquetas.count("Confianza media") == 2
    assert etiquetas.count("Predicción") == 2
    assert etiquetas.count("MSE en esta ventana") == 4
    assert etiquetas.count("MSE en prueba") == 4


def test_la_pestana_de_series_compara_las_cuatro_redes(app):
    tabla = _tabla(app, "MSE en esta ventana")
    assert tabla is not None
    assert len(tabla) == 4
    assert "MSE en prueba" in tabla.columns


def test_cambiar_de_senal_no_rompe_la_pestana(app):
    for nombre in ["Coseno", "Aleatoria", "Seno"]:
        [radio for radio in app.radio if radio.key == "ser_senal"][0].set_value(
            nombre
        ).run()
        assert app.exception == []
        assert _etiquetas(app).count("MSE en esta ventana") == 4
        assert _tabla(app, "MSE en esta ventana") is not None


def test_apagar_una_red_de_series_la_saca_de_la_tabla(app):
    _encender(app, "serie_gru")
    assert len(_tabla(app, "MSE en esta ventana")) == 4

    try:
        _interruptor(app, "serie_gru").set_value(False).run()
        assert app.exception == []
        assert _etiquetas(app).count("MSE en esta ventana") == 3
        assert len(_tabla(app, "MSE en esta ventana")) == 3
    finally:
        _encender(app, "serie_gru")

    assert len(_tabla(app, "MSE en esta ventana")) == 4


def test_apagar_una_red_la_saca_de_la_comparacion(app):
    _encender(app, "convolucional")
    assert _tabla(app, "Números leídos") is not None

    try:
        _interruptor(app, "convolucional").set_value(False).run()
        assert app.exception == []
        assert _interruptor(app, "convolucional").value is False
        assert "Red desactivada." in [info.value for info in app.info]
        assert _etiquetas(app).count("Números leídos") == 1
        # con una sola red activa no hay nada que comparar
        assert _tabla(app, "Números leídos") is None
    finally:
        _encender(app, "convolucional")

    assert _etiquetas(app).count("Números leídos") == 2
    assert _tabla(app, "Números leídos") is not None


def test_la_tabla_de_digitos_compara_las_dos_redes(app):
    _encender(app, "densa")
    _encender(app, "convolucional")

    tabla = _tabla(app, "Números leídos")
    assert tabla is not None
    assert len(tabla) == 2
    assert {"Números leídos", "Confianza media", "Exactitud en prueba"} <= set(tabla.columns)
    assert "¿Acierta?" in tabla.columns


def test_la_tabla_de_regresion_compara_las_dos_redes(app):
    tabla = _tabla(app, "Error cuadrático en prueba")
    assert tabla is not None
    assert len(tabla) == 2
    assert {"Predicción", "Real", "Error"} <= set(tabla.columns)


def test_cambiar_de_muestra_cambia_la_entrada(app):
    """Cambia el origen a MNIST y mueve el deslizador de muestras."""
    origen = [radio for radio in app.radio if radio.key == "dig_origen"][0]
    origen.set_value("Muestra de MNIST").run()
    assert app.exception == []

    deslizador = [s for s in app.slider if s.key == "dig_indice"][0]
    deslizador.set_value(7).run()
    assert app.exception == []
    assert [s for s in app.slider if s.key == "dig_indice"][0].value == 7
    assert _etiquetas(app).count("Números leídos") == 2
