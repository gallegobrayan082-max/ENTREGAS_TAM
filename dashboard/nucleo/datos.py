"""Datos de las dos familias.

Nada se descarga dos veces: MNIST se carga una vez y se reutiliza. La recta y
la onda son funciones deterministas, así que entrenamiento y dashboard ven
exactamente los mismos puntos.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import tensorflow as tf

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
