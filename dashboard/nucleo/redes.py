"""Arquitecturas, copiadas de los cuadernos de la carpeta.

Todas son `tf.keras.Model` funcionales con capas con nombre, porque el
dashboard necesita mirar dentro de la red convolucional (filtros y mapas de
características) y `get_layer` exige nombres estables.

Correspondencia con los cuadernos:

=====================  ====================================================
Red                    Origen
=====================  ====================================================
densa                  `scratchpad_General(2)` celda 2 (64-64-10)
convolucional          `Copia_de_Perceptrones (4)` celda 10 (32-64)
lineal                 `scratchpad_General(2)` celdas 15-18
coseno                 `scratchpad_General(2)` celdas 20-24
serie_dnn              `scratchpad_General(2)` celda 32
serie_rnn              `scratchpad_General(2)` celda 32
serie_lstm             `scratchpad_General(2)` celda 32
serie_gru              `scratchpad_General(2)` celda 32
=====================  ====================================================
"""

from __future__ import annotations

import tensorflow as tf

LADO = 28
"""Lado de la imagen de MNIST."""

PIXELES = LADO * LADO
"""Cuántos números recibe la red densa."""

CLASES = 10
"""Dígitos del 0 al 9."""

VENTANA = 250
"""Muestras que se le dan a una red de series de tiempo (perfil rápido).

El cuaderno usa 1000. Con 1000 una época de LSTM tarda ~1,6 min en CPU; con
250 tarda ~6 s. El entrenador acepta `--completo` para reproducir 1000/200.
"""

HORIZONTE = 50
"""Muestras que predice una red de series de tiempo (perfil rápido)."""

VENTANA_CUADERNO = 1000
HORIZONTE_CUADERNO = 200

PASO = 100
"""Separación entre ventanas consecutivas."""

COLOR_ENTRADA = "tab:blue"
COLOR_REAL = "black"
COLORES = {
    "densa": "tab:blue",
    "convolucional": "tab:orange",
    "lineal": "tab:cyan",
    "coseno": "tab:purple",
    "serie_dnn": "tab:blue",
    "serie_rnn": "tab:orange",
    "serie_lstm": "tab:green",
    "serie_gru": "tab:red",
}


# ------------------------------------------------------------------- dígitos


def densa() -> tf.keras.Model:
    """Perceptrón multicapa 784-64-64-10, como en el cuaderno."""
    entrada = tf.keras.layers.Input((PIXELES,), name="entrada")
    x = tf.keras.layers.Dense(64, activation="relu", name="oculta_1")(entrada)
    x = tf.keras.layers.Dense(64, activation="relu", name="oculta_2")(x)
    salida = tf.keras.layers.Dense(CLASES, activation="softmax", name="salida")(x)
    return tf.keras.Model(entrada, salida, name="densa")


def convolucional() -> tf.keras.Model:
    """Dos convoluciones 32 y 64 con su pooling, como en el cuaderno.

    Las capas se llaman `convolucion_1` y `convolucion_2` porque son las que
    la interfaz busca para dibujar filtros y mapas de características.
    """
    entrada = tf.keras.layers.Input((LADO, LADO, 1), name="entrada")
    x = tf.keras.layers.Conv2D(
        32, 3, padding="same", activation="relu", name="convolucion_1"
    )(entrada)
    x = tf.keras.layers.MaxPooling2D(2, name="pooling_1")(x)
    x = tf.keras.layers.Conv2D(
        64, 3, padding="same", activation="relu", name="convolucion_2"
    )(x)
    x = tf.keras.layers.MaxPooling2D(2, name="pooling_2")(x)
    x = tf.keras.layers.Flatten(name="aplanado")(x)
    salida = tf.keras.layers.Dense(CLASES, activation="softmax", name="salida")(x)
    return tf.keras.Model(entrada, salida, name="convolucional")


# ---------------------------------------------------------------- regresión


def lineal() -> tf.keras.Model:
    """Una sola neurona lineal: la recta del cuaderno (`y = 3x + 1`)."""
    entrada = tf.keras.layers.Input((1,), name="tiempo")
    salida = tf.keras.layers.Dense(1, name="salida")(entrada)
    return tf.keras.Model(entrada, salida, name="lineal")


def coseno() -> tf.keras.Model:
    """Tres capas ocultas de 64, para la onda del cuaderno."""
    entrada = tf.keras.layers.Input((1,), name="tiempo")
    x = tf.keras.layers.Dense(64, activation="relu", name="oculta_1")(entrada)
    x = tf.keras.layers.Dense(64, activation="relu", name="oculta_2")(x)
    x = tf.keras.layers.Dense(64, activation="relu", name="oculta_3")(x)
    salida = tf.keras.layers.Dense(1, activation="linear", name="salida")(x)
    return tf.keras.Model(entrada, salida, name="coseno")


# ----------------------------------------------------------- series de tiempo


def serie_dnn(ventana: int = VENTANA, horizonte: int = HORIZONTE) -> tf.keras.Model:
    """Densa sobre la ventana entera: mira las 250 muestras de golpe."""
    entrada = tf.keras.layers.Input((ventana,), name="ventana")
    x = tf.keras.layers.Dense(64, activation="relu", name="oculta")(entrada)
    salida = tf.keras.layers.Dense(horizonte, name="salida")(x)
    return tf.keras.Model(entrada, salida, name="serie_dnn")


def serie_rnn(ventana: int = VENTANA, horizonte: int = HORIZONTE) -> tf.keras.Model:
    entrada = tf.keras.layers.Input((ventana, 1), name="ventana")
    x = tf.keras.layers.SimpleRNN(32, name="recurrente")(entrada)
    salida = tf.keras.layers.Dense(horizonte, name="salida")(x)
    return tf.keras.Model(entrada, salida, name="serie_rnn")


def serie_lstm(ventana: int = VENTANA, horizonte: int = HORIZONTE) -> tf.keras.Model:
    entrada = tf.keras.layers.Input((ventana, 1), name="ventana")
    x = tf.keras.layers.LSTM(32, name="memoria")(entrada)
    salida = tf.keras.layers.Dense(horizonte, name="salida")(x)
    return tf.keras.Model(entrada, salida, name="serie_lstm")


def serie_gru(ventana: int = VENTANA, horizonte: int = HORIZONTE) -> tf.keras.Model:
    entrada = tf.keras.layers.Input((ventana, 1), name="ventana")
    x = tf.keras.layers.GRU(32, name="compuerta")(entrada)
    salida = tf.keras.layers.Dense(horizonte, name="salida")(x)
    return tf.keras.Model(entrada, salida, name="serie_gru")


def constructor_serie(clave: str):
    """Devuelve el constructor de una red de series a partir de su clave."""
    return {
        "serie_dnn": serie_dnn,
        "serie_rnn": serie_rnn,
        "serie_lstm": serie_lstm,
        "serie_gru": serie_gru,
    }[clave]
