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
serie_dnn              `scratchpad_General(2)` celda 32 (64 -> p)
serie_rnn              `scratchpad_General(2)` celda 32 (SimpleRNN 32 -> p)
serie_lstm             `scratchpad_General(2)` celda 32 (LSTM 32 -> p)
serie_gru              `scratchpad_General(2)` celda 32 (GRU 32 -> p)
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


# ------------------------------------------------------------------- series


def serie_dnn(w: int, p: int) -> tf.keras.Model:
    """Ventana plana de `w` muestras que predice las `p` siguientes."""
    entrada = tf.keras.layers.Input((w,), name="entrada")
    x = tf.keras.layers.Dense(64, activation="relu", name="oculta")(entrada)
    salida = tf.keras.layers.Dense(p, name="salida")(x)
    return tf.keras.Model(entrada, salida, name="serie_dnn")


def serie_rnn(w: int, p: int) -> tf.keras.Model:
    """Recurrente simple sobre la ventana, un paso por muestra."""
    entrada = tf.keras.layers.Input((w, 1), name="entrada")
    x = tf.keras.layers.SimpleRNN(64, name="recurrente")(entrada)
    salida = tf.keras.layers.Dense(p, name="salida")(x)
    return tf.keras.Model(entrada, salida, name="serie_rnn")


def serie_lstm(w: int, p: int) -> tf.keras.Model:
    """LSTM de 32 unidades para retener dependencias largas de la ventana."""
    entrada = tf.keras.layers.Input((w, 1), name="entrada")
    x = tf.keras.layers.LSTM(64, name="recurrente")(entrada)
    salida = tf.keras.layers.Dense(p, name="salida")(x)
    return tf.keras.Model(entrada, salida, name="serie_lstm")


def serie_gru(w: int, p: int) -> tf.keras.Model:
    """GRU de 32 unidades, la variante compacta de la LSTM."""
    entrada = tf.keras.layers.Input((w, 1), name="entrada")
    x = tf.keras.layers.GRU(64, name="recurrente")(entrada)
    salida = tf.keras.layers.Dense(p, name="salida")(x)
    return tf.keras.Model(entrada, salida, name="serie_gru")
