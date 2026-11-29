"""Datos de las tres familias.

Nada se descarga dos veces: MNIST se carga una vez y se reutiliza. La serie de
tiempo es sintética y reproducible, así que la misma semilla da la misma señal
en el entrenamiento y en el dashboard.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import tensorflow as tf

from . import redes

SERIE_N = 16000
"""Muestras de la serie sintética (el cuaderno usa 40000)."""

SERIE_SEMILLA = 42

FRACCIONES_SERIE = (0.70, 0.15, 0.15)
"""Entrenamiento, validación y prueba, en ese orden cronológico."""


# ------------------------------------------------------------------- dígitos


@lru_cache(maxsize=1)
def mnist():
    """MNIST normalizado a `[0, 1]`, con la forma de cada red.

    Devuelve `(x_train, y_train, x_test, y_test)`; las imágenes quedan como
    `(n, 28, 28)` y la red densa las aplana ella misma.
    """
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    return (
        x_train.astype("float32") / 255.0,
        y_train.astype("int64"),
        x_test.astype("float32") / 255.0,
        y_test.astype("int64"),
    )


# ---------------------------------------------------------------- regresión


def datos_lineal() -> tuple[np.ndarray, np.ndarray]:
    """La recta del cuaderno: `y = 3x + 1` con `x` de -10 a 10."""
    x = np.arange(-10, 10, 0.01, dtype="float32").reshape(-1, 1)
    y = 3.0 * x + 1.0
    return x, y.astype("float32")


def datos_coseno() -> tuple[np.ndarray, np.ndarray]:
    """La onda del cuaderno: coseno de 2 Hz muestreado a 1 kHz entre -2 y 2."""
    frecuencia = 2.0
    muestreo = 1000.0
    t = np.arange(-2, 2, 1 / muestreo, dtype="float32").reshape(-1, 1)
    y = np.cos(2 * np.pi * frecuencia * t).astype("float32")
    return t, y


# ----------------------------------------------------------- series de tiempo


def serie_sintetica(n: int = SERIE_N, semilla: int = SERIE_SEMILLA) -> np.ndarray:
    """Tendencia + ciclo lento + ciclo rápido + ruido, como en el cuaderno.

    Es una señal de sensor cualquiera: crece despacio, ondula y tiembla. Sirve
    para comparar arquitecturas porque es difícil de memorizar y fácil de
    mirar.
    """
    generador = np.random.default_rng(semilla)
    t = np.arange(n)
    tendencia = 0.000025 * t
    ciclo_lento = 0.6 * np.sin(2 * np.pi * t / 2400)
    ciclo_rapido = 0.15 * np.sin(2 * np.pi * t / 450)
    ruido = 0.025 * generador.standard_normal(n)
    serie = 20 + tendencia + ciclo_lento + ciclo_rapido + ruido
    return serie.astype("float32")


def ventanas(
    senal: np.ndarray, ventana: int, horizonte: int, paso: int
) -> tuple[np.ndarray, np.ndarray]:
    """Parte una señal en pares (ventana de entrada, futuro a predecir)."""
    entradas, salidas = [], []
    for inicio in range(0, len(senal) - ventana - horizonte + 1, paso):
        entradas.append(senal[inicio : inicio + ventana])
        salidas.append(senal[inicio + ventana : inicio + ventana + horizonte])
    return (
        np.asarray(entradas, dtype="float32"),
        np.asarray(salidas, dtype="float32"),
    )


def partir_serie(
    serie: np.ndarray | None = None,
    ventana: int = redes.VENTANA,
    horizonte: int = redes.HORIZONTE,
    paso: int = redes.PASO,
    fracciones: tuple[float, float, float] = FRACCIONES_SERIE,
) -> dict:
    """Divide la serie por tiempo y arma las ventanas de cada tramo.

    La normalización usa **solo** las estadísticas del tramo de entrenamiento,
    y los tres tramos no se solapan: así el tramo de prueba es futuro de
    verdad, que es lo que hace honesta la comparación entre redes.

    Devuelve un diccionario con `x_train`, `y_train`, `x_val`, `y_val`,
    `x_test`, `y_test`, `media`, `desviacion`, `ventana` y `horizonte`.
    """
    if serie is None:
        serie = serie_sintetica()

    n = len(serie)
    fin_train = int(n * fracciones[0])
    fin_val = int(n * (fracciones[0] + fracciones[1]))

    tramo_train = serie[:fin_train]
    tramo_val = serie[fin_train:fin_val]
    tramo_test = serie[fin_val:]

    media = float(tramo_train.mean())
    desviacion = float(tramo_train.std()) or 1.0

    def normalizar(tramo: np.ndarray) -> np.ndarray:
        return ((tramo - media) / desviacion).astype("float32")

    x_train, y_train = ventanas(normalizar(tramo_train), ventana, horizonte, paso)
    x_val, y_val = ventanas(normalizar(tramo_val), ventana, horizonte, paso)
    x_test, y_test = ventanas(normalizar(tramo_test), ventana, horizonte, paso)

    return {
        "x_train": x_train,
        "y_train": y_train,
        "x_val": x_val,
        "y_val": y_val,
        "x_test": x_test,
        "y_test": y_test,
        "media": media,
        "desviacion": desviacion,
        "ventana": ventana,
        "horizonte": horizonte,
    }


def desnormalizar(valores, media: float, desviacion: float) -> np.ndarray:
    """Vuelve a las unidades del sensor."""
    return np.asarray(valores, dtype="float64") * desviacion + media


def preparar_entrada_serie(x: np.ndarray, clave: str) -> np.ndarray:
    """Da a la red la forma que pide: `(n, ventana)` o `(n, ventana, 1)`.

    La DNN come la ventana plana; las recurrentes necesitan el canal explícito.
    """
    if clave == "serie_dnn":
        return x
    return x[..., np.newaxis]
