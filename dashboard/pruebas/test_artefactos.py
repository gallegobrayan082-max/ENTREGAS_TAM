"""Pruebas de los artefactos entrenados y de las gráficas que los muestran.

Se saltan si todavía no se corrió `python -m nucleo.entrenar`, para que la
suite del código no dependa de horas de cómputo.
"""

from __future__ import annotations

import numpy as np
import pytest

from nucleo import catalogo, datos, graficas

faltan = catalogo.faltantes()
pytestmark = pytest.mark.skipif(
    bool(faltan), reason=f"faltan modelos entrenados: {', '.join(faltan)}"
)


@pytest.fixture(scope="module")
def mnist():
    return datos.mnist()


def test_las_dos_redes_de_digitos_superan_el_azar(mnist):
    _, _, x_test, y_test = mnist
    muestra = 500
    esperado = y_test[:muestra]
    for clave in ("densa", "convolucional"):
        modelo = catalogo.cargar(clave)
        if clave == "densa":
            entrada = x_test[:muestra].reshape(muestra, -1)
        else:
            entrada = x_test[:muestra][..., np.newaxis]
        salida = np.asarray(modelo(entrada, training=False))
        aciertos = float((salida.argmax(axis=1) == esperado).mean())
        assert aciertos > 0.9, f"{clave} quedó en {aciertos:.2%}"


def test_la_convolucional_expone_filtros_y_mapas(mnist):
    x_train, _, _, _ = mnist
    parche = x_train[0]
    modelo = catalogo.cargar("convolucional")

    for capa, cantidad in (("convolucion_1", 32), ("convolucion_2", 64)):
        figura = graficas.filtros(modelo, capa, columnas=8)
        ejes = [eje for eje in figura.axes if eje.has_data()]
        assert len(ejes) == cantidad
        figura.clf()

        figura = graficas.mapas(modelo, parche, capa, columnas=8)
        ejes = [eje for eje in figura.axes if eje.has_data()]
        assert len(ejes) == cantidad
        figura.clf()


def test_las_series_pronostican_el_horizonte_completo():
    config = catalogo.config_series()
    tramos = datos.partir_serie(
        serie=datos.serie_sintetica(config["n"], config["semilla"]),
        ventana=config["ventana"],
        horizonte=config["horizonte"],
        paso=config["paso"],
    )
    ventana = tramos["x_test"][0]
    for clave in ("serie_dnn", "serie_rnn", "serie_lstm", "serie_gru"):
        modelo = catalogo.cargar(clave)
        entrada = datos.preparar_entrada_serie(ventana[np.newaxis], clave)
        salida = np.asarray(modelo(entrada, training=False))
        assert salida.shape == (1, config["horizonte"])


def test_las_graficas_devuelven_figuras_cerrables():
    figura = graficas.probabilidades(np.full(10, 0.1), digito=3)
    assert figura is not None
    figura.clf()

    figura = graficas.entrada_serie(np.zeros(100), "ventana")
    assert len(figura.axes) == 1
    figura.clf()

    figura = graficas.salida_serie(np.zeros(50), np.zeros(50), "salida")
    assert len(figura.axes) == 1
    figura.clf()
