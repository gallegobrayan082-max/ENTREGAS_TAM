"""Pruebas del núcleo: catálogo, formas, datos y preprocesamiento.

No necesitan modelos entrenados salvo la última, que se salta si faltan.
"""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from nucleo import catalogo, datos, redes
from nucleo.imagenes import (
    binarizar,
    caja_de_tinta,
    de_lienzo,
    preparar_28x28,
    preparar_desde_grises,
)


# ------------------------------------------------------------------ catálogo


def test_hay_ocho_redes_en_tres_familias():
    assert len(catalogo.REDES) == 8
    assert {red.familia for red in catalogo.REDES} == {"digitos", "regresion", "series"}
    assert len(catalogo.de_familia("digitos")) == 2
    assert len(catalogo.de_familia("regresion")) == 2
    assert len(catalogo.de_familia("series")) == 4


def test_cada_red_declara_su_entrada_y_su_salida():
    for red in catalogo.REDES:
        assert red.nombre.strip(), red.clave
        assert red.entrada.strip(), red.clave
        assert red.salida.strip(), red.clave
        assert red.metrica.strip(), red.clave


def test_las_claves_son_unicas():
    claves = [red.clave for red in catalogo.REDES]
    assert len(claves) == len(set(claves))


# --------------------------------------------------------------------- formas


@pytest.mark.parametrize(
    "clave, forma_entrada, forma_salida",
    [
        ("densa", (None, 784), (None, 10)),
        ("convolucional", (None, 28, 28, 1), (None, 10)),
        ("lineal", (None, 1), (None, 1)),
        ("coseno", (None, 1), (None, 1)),
        ("serie_dnn", (None, 250), (None, 50)),
        ("serie_rnn", (None, 250, 1), (None, 50)),
        ("serie_lstm", (None, 250, 1), (None, 50)),
        ("serie_gru", (None, 250, 1), (None, 50)),
    ],
)
def test_la_arquitectura_coincide_con_lo_que_promete(clave, forma_entrada, forma_salida):
    """Cada red recibe y devuelve lo que dice su ficha, ni más ni menos."""
    modelo = catalogo.POR_CLAVE[clave].constructor()
    assert modelo.input_shape == forma_entrada
    assert modelo.output_shape == forma_salida


def test_la_convolucional_tiene_las_capas_que_la_interfaz_busca():
    modelo = redes.convolucional()
    assert modelo.get_layer("convolucion_1").get_weights()[0].shape == (3, 3, 1, 32)
    assert modelo.get_layer("convolucion_2").get_weights()[0].shape == (3, 3, 32, 64)


# ------------------------------------------------------------------- datos


def test_la_serie_se_parte_por_tiempo_sin_solaparse():
    tramos = datos.partir_serie(ventana=100, horizonte=20, paso=50)
    largo_ventana = tramos["x_train"].shape[1]
    salida = tramos["y_train"].shape[1]
    assert largo_ventana == 100
    assert salida == 20
    assert len(tramos["x_train"]) > len(tramos["x_test"])
    for nombre in ("x_train", "y_train", "x_val", "y_val", "x_test", "y_test"):
        assert tramos[nombre].ndim == 2
        assert tramos[nombre].dtype == np.float32


def test_la_normalizacion_usa_solo_el_tramo_de_entrenamiento():
    serie = datos.serie_sintetica(4000, semilla=7)
    tramos = datos.partir_serie(serie=serie, ventana=50, horizonte=10, paso=25)
    esperado = float(serie[: int(len(serie) * 0.70)].mean())
    assert tramos["media"] == pytest.approx(esperado)
    # el tramo de prueba es futuro: su media no se usa para normalizar
    assert tramos["media"] != pytest.approx(float(serie[-500:].mean()), abs=1e-4)


def test_desnormalizar_deshace_la_normalizacion():
    valores = np.array([-1.0, 0.0, 1.0], dtype="float32")
    crudo = datos.desnormalizar(valores, media=20.0, desviacion=2.0)
    assert np.allclose(crudo, [18.0, 20.0, 22.0])


def test_las_entradas_de_series_respetan_la_forma_de_cada_red():
    ventanas = np.zeros((4, 100), dtype="float32")
    assert datos.preparar_entrada_serie(ventanas, "serie_dnn").shape == (4, 100)
    assert datos.preparar_entrada_serie(ventanas, "serie_lstm").shape == (4, 100, 1)


def test_la_recta_y_el_coseno_son_los_del_cuaderno():
    x, y = datos.datos_lineal()
    assert np.allclose(y, 3 * x + 1)
    t, c = datos.datos_coseno()
    assert np.allclose(c, np.cos(2 * np.pi * 2 * t))


# ------------------------------------------------------- preprocesamiento


def _digito_de_prueba(fondo_claro: bool) -> Image.Image:
    """Un '1' dibujado grueso, sobre fondo blanco o sobre fondo negro."""
    imagen = Image.new("L", (96, 96), 255 if fondo_claro else 0)
    dibujo = ImageDraw.Draw(imagen)
    tinta = 0 if fondo_claro else 255
    dibujo.line([(48, 18), (48, 78)], fill=tinta, width=12)
    dibujo.line([(48, 78), (30, 78)], fill=tinta, width=12)
    return imagen


def test_el_mismo_digito_con_fondo_blanco_o_negro_da_el_mismo_parche():
    """El requisito del cuaderno: los dos dominios se reconocen igual."""
    claro = preparar_28x28(_digito_de_prueba(fondo_claro=True))
    oscuro = preparar_28x28(_digito_de_prueba(fondo_claro=False))

    assert claro.shape == (28, 28) == oscuro.shape
    # el trazo queda claro y el fondo oscuro en los dos casos
    assert claro.mean() < 0.35
    assert oscuro.mean() < 0.35
    assert claro.max() > 0.8 and oscuro.max() > 0.8
    correlacion = np.corrcoef(claro.ravel(), oscuro.ravel())[0, 1]
    assert correlacion > 0.85


def test_invertir_forzado_solo_actua_cuando_hace_falta():
    """Forzar la inversión no debe cambiar un caso que el automático ya acierta."""
    claro = _digito_de_prueba(fondo_claro=True)
    assert np.allclose(preparar_28x28(claro), preparar_28x28(claro, invertir=True), atol=0.02)

    # en un dígito claro sobre fondo negro, forzar la inversión sí lo estropea
    oscuro = _digito_de_prueba(fondo_claro=False)
    automatico = preparar_28x28(oscuro)
    forzado = preparar_28x28(oscuro, invertir=True)
    assert forzado.mean() > automatico.mean() + 0.2


def test_una_imagen_en_blanco_no_rompe_nada():
    vacia = Image.new("L", (40, 40), 255)
    parche = preparar_28x28(vacia)
    assert parche.shape == (28, 28)
    assert np.allclose(parche, 0.0)
    assert caja_de_tinta(np.zeros((10, 10), dtype="float32")) is None


def test_otsu_separa_dos_grupos_de_intensidad():
    gris = np.concatenate([np.full(100, 0.1), np.full(100, 0.9)]).reshape(20, 10)
    tinta = binarizar(gris)
    assert int(tinta.sum()) == 100
    assert np.all(tinta.ravel()[:100] == False)  # noqa: E712 - el nivel bajo es fondo
    assert np.all(tinta.ravel()[100:] == True)  # noqa: E712 - el nivel alto es tinta

def _lienzo_con_trazo(lado: int = 280) -> np.ndarray:
    """Lo que devuelve el componente: RGBA con trazo blanco sobre fondo negro."""
    gris = Image.new("L", (lado, lado), 0)
    dibujo = ImageDraw.Draw(gris)
    dibujo.line([(lado // 2, 60), (lado // 2, lado - 60)], fill=255, width=18)
    dibujo.line([(lado // 2, lado - 60), (lado // 3, lado - 60)], fill=255, width=18)
    canal = np.asarray(gris, dtype=np.uint8)
    alfa = np.full((lado, lado), 255, dtype=np.uint8)
    return np.stack([canal, canal, canal, alfa], axis=-1)


def test_el_lienzo_ya_viene_en_blanco_sobre_negro():
    gris = de_lienzo(_lienzo_con_trazo())

    assert gris.shape == (280, 280)
    assert gris.dtype == np.float32
    assert gris[0, 0] == pytest.approx(0.0)  # el fondo negro es 0
    assert gris.max() == pytest.approx(1.0)  # el trazo blanco es 1
    assert gris.mean() < 0.2


def test_el_parche_del_lienzo_conserva_el_trazo_claro_y_centrado():
    gris = de_lienzo(_lienzo_con_trazo())
    forzado = preparar_desde_grises(gris, invertir=False)
    automatico = preparar_desde_grises(gris)

    assert forzado.shape == (28, 28)
    assert forzado.max() > 0.8
    assert np.allclose(forzado, automatico, atol=0.05)
    # el trazo no toca los bordes: queda encajado y centrado como en MNIST
    assert forzado[0, :].max() < 0.2
    assert forzado[:, 0].max() < 0.2


def test_la_red_siempre_recibe_blanco_sobre_negro():
    """Contrato de entrada: venga de donde venga, el trazo es lo claro."""
    for fondo_claro in (True, False):
        parche = preparar_28x28(_digito_de_prueba(fondo_claro=fondo_claro))
        assert parche.shape == (28, 28)
        assert parche.max() > 0.8  # hay trazo claro
        assert float(np.median(parche)) < 0.2  # el fondo es negro
