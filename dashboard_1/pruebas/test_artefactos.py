"""Pruebas de los artefactos entrenados y de las gráficas que los muestran.

Se saltan si todavía no se corrió `python -m nucleo.entrenar`, para que la
suite del código no dependa de horas de cómputo.
"""

from __future__ import annotations

import numpy as np
import pytest

from nucleo import catalogo, datos, graficas, imagenes, segmentacion

CLAVES_BASE = ("densa", "convolucional", "lineal", "coseno")
CLAVES_SERIE = tuple(red.clave for red in catalogo.de_familia("series"))
SENALES_SERIE = tuple(datos.SENALES.values())

faltan_base = [clave for clave in catalogo.faltantes() if clave in CLAVES_BASE]
pytestmark = pytest.mark.skipif(
    bool(faltan_base),
    reason=f"faltan modelos entrenados: {', '.join(faltan_base)}",
)


def _entrada_serie(clave: str, x: np.ndarray) -> np.ndarray:
    """Las recurrentes piden `(n, w, 1)`; la densa recibe `(n, w)`."""
    return x[..., np.newaxis] if clave != "serie_dnn" else x


def _combinaciones():
    """Las 12 parejas red/señal, cada una se salta si falta su artefacto."""
    for clave in CLAVES_SERIE:
        for senal in SENALES_SERIE:
            yield pytest.param(
                clave,
                senal,
                marks=pytest.mark.skipif(
                    not catalogo.existe_serie(clave, senal),
                    reason=f"falta {catalogo.archivo_serie(clave, senal)}",
                ),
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


def test_dos_muestras_de_mnist_en_una_imagen_se_leen_por_separado(mnist):
    """El caso del `34`: la geometría parte la imagen y la red lee cada bloque."""
    _, _, x_test, y_test = mnist
    modelo = catalogo.cargar("densa")

    # Dos muestras que la densa acierte **con el mismo recorte que usa el lienzo**,
    # para probar la geometría y la lectura, no el azar del clasificador.
    recortes = []
    for imagen in x_test[:80]:
        caja = imagenes.caja_de_tinta(imagen) or (0, 0, 28, 28)
        recortes.append(imagenes.parche_de_caja(imagen, caja).reshape(-1))
    lecturas_previas = np.asarray(modelo(np.stack(recortes), training=False)).argmax(axis=1)
    elegidos = [
        indice for indice in range(80) if lecturas_previas[indice] == y_test[indice]
    ][:2]
    assert len(elegidos) == 2

    lienzo = np.zeros((28, 28 * 2 + 6), dtype="float32")
    lienzo[:, :28] = x_test[elegidos[0]]
    lienzo[:, 34:] = x_test[elegidos[1]]

    cajas = segmentacion.digitos(lienzo)
    assert len(cajas) == 2

    parches = [imagenes.parche_de_caja(lienzo, caja) for caja in cajas]
    lecturas = [
        int(np.asarray(modelo(parche.reshape(1, -1)), dtype=np.float32).argmax())
        for parche in parches
    ]
    assert lecturas == [int(y_test[elegidos[0]]), int(y_test[elegidos[1]])]


def test_las_graficas_devuelven_figuras_cerrables():
    figura = graficas.probabilidades([np.full(10, 0.1)], ["dígito 1"])
    assert len(figura.axes) == 1
    figura.clf()

    figura = graficas.probabilidades(
        [np.full(10, 0.1)] * 3, [f"dígito {indice + 1}" for indice in range(3)]
    )
    assert len(figura.axes) == 3
    figura.clf()

    figura = graficas.lienzo_segmentado(np.zeros((28, 28)), [(0, 0, 28, 28)], ["7"])
    assert len(figura.axes) == 1
    figura.clf()


@pytest.mark.parametrize("clave,senal", list(_combinaciones()))
def test_cada_red_de_series_aprende_su_senal(clave, senal):
    """Las 12 combinaciones predicen con forma `(1, p)` y mejor que la media."""
    ficha = catalogo.red(clave).ficha
    w, p = int(ficha["w"]), int(ficha["p"])
    _, y = datos.senales()[senal]
    _, _, test, _, _ = datos.partir_serie(y)
    x, objetivo = datos.ventanas(test, w, p)
    if len(x) == 0:
        pytest.skip("el tramo de prueba no alcanza para una ventana")

    modelo = catalogo.cargar(clave, senal=senal)
    prediccion = np.asarray(modelo(_entrada_serie(clave, x[:1]), training=False))

    assert prediccion.shape == (1, p)
    mse = float(np.mean((prediccion[0] - objetivo[0]) ** 2))
    assert np.isfinite(mse)
    assert mse < float(np.var(objetivo)), f"{clave}/{senal} no superó la media"


def test_las_graficas_de_series_devuelven_figuras_cerrables():
    t = np.arange(300)
    figura = graficas.serie_entrada(t, np.sin(t / 10))
    assert len(figura.axes) == 1
    figura.clf()

    futuro = np.arange(300, 350)
    real = np.cos(futuro / 10)
    figura = graficas.serie_salida(
        futuro, real, {"serie_dnn": real * 0.9, "serie_lstm": real * 0.95}
    )
    assert len(figura.axes) == 1
    figura.clf()
