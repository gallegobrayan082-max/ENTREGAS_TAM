"""Gráficas de entrada y salida de cada red.

Todas devuelven una `matplotlib.figure.Figure` que la app pinta con
`st.pyplot`. Nada de `plt.show()`: aquí no hay ventana interactiva.

Las dos gráficas que el cuaderno de perceptrones exige —filtros de las dos
convoluciones y mapas de características— están en `filtros` y `mapas`.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from . import redes

plt.rcParams.update({"figure.dpi": 110, "axes.grid": False})

PALETA = "tab10"


# ------------------------------------------------------------------- dígitos


def entrada_digito(parche: np.ndarray, titulo: str = "Entrada · 28×28") -> plt.Figure:
    """La imagen tal como la ve la red."""
    figura, eje = plt.subplots(figsize=(2.6, 2.6))
    eje.imshow(np.asarray(parche), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    eje.set_title(titulo, fontsize=9)
    eje.axis("off")
    figura.tight_layout()
    return figura


def probabilidades(probabilidades: np.ndarray, digito: int | None = None) -> plt.Figure:
    """La salida de las redes de dígitos: una barra por clase."""
    valores = np.asarray(probabilidades, dtype=float).ravel()
    figura, eje = plt.subplots(figsize=(4.2, 2.6))
    colores = ["#d1d5db"] * len(valores)
    if digito is not None and 0 <= digito < len(colores):
        colores[digito] = "#2563eb"
    eje.bar(np.arange(len(valores)), valores, color=colores)
    eje.set_xticks(np.arange(len(valores)))
    eje.set_xlim(-0.6, len(valores) - 0.4)
    eje.set_ylim(0, 1.02)
    eje.set_xlabel("dígito", fontsize=8)
    eje.set_ylabel("probabilidad", fontsize=8)
    eje.set_title("Salida · probabilidad por dígito", fontsize=9)
    eje.tick_params(labelsize=7)
    figura.tight_layout()
    return figura


def _rejilla(
    imagenes: list[np.ndarray],
    titulo: str,
    columnas: int = 8,
    cmap: str = "gray",
) -> plt.Figure:
    """Una rejilla de parches pequeños, con el título de cada uno."""
    total = len(imagenes)
    filas = int(np.ceil(total / columnas))
    figura, ejes = plt.subplots(
        filas, columnas, figsize=(columnas * 1.05, filas * 1.15)
    )
    ejes = np.atleast_1d(ejes).ravel()
    for eje in ejes:
        eje.axis("off")
    for indice, (eje, imagen) in enumerate(zip(ejes, imagenes)):
        eje.imshow(np.asarray(imagen), cmap=cmap, interpolation="nearest")
        eje.set_title(str(indice), fontsize=5, pad=1)
    figura.suptitle(titulo, fontsize=9)
    figura.tight_layout()
    return figura


def filtros(modelo: tf.keras.Model, capa: str, columnas: int = 8) -> plt.Figure:
    """Los pesos de una convolución, uno por filtro.

    En `convolucion_1` cada filtro es de 3×3×1 y se dibuja tal cual. En
    `convolucion_2` cada filtro es de 3×3×32; para verlo en una sola imagen se
    resume con la norma sobre los canales de entrada, que es dónde está la
    fuerza del filtro.
    """
    pesos = modelo.get_layer(capa).get_weights()[0]
    if pesos.ndim == 4:
        _, _, canales, cantidad = pesos.shape
    else:  # pragma: no cover - una convolución siempre trae 4 dimensiones
        return _rejilla([], capa)

    if canales == 1:
        parches = [pesos[:, :, 0, indice] for indice in range(cantidad)]
        limite = max(float(np.abs(parche).max()) for parche in parches) or 1.0
        parches = [parche / limite for parche in parches]
    else:
        parches = [np.linalg.norm(pesos[:, :, :, indice], axis=2) for indice in range(cantidad)]
        limite = max(float(parche.max()) for parche in parches) or 1.0
        parches = [parche / limite for parche in parches]

    return _rejilla(parches, f"Filtros de {capa} ({cantidad})", columnas)


def mapas(
    modelo: tf.keras.Model,
    parche: np.ndarray,
    capa: str,
    columnas: int = 8,
) -> plt.Figure:
    """Los mapas de características que activa una imagen en una capa.

    Se construye un modelo auxiliar que corta la red en esa capa, se le pasa la
    misma imagen y se dibuja cada canal de activación.
    """
    submodelo = tf.keras.Model(inputs=modelo.input, outputs=modelo.get_layer(capa).output)
    entrada = np.asarray(parche, dtype="float32")
    if len(modelo.input_shape) == 4:
        entrada = entrada.reshape(1, entrada.shape[0], entrada.shape[1], 1)
    else:  # pragma: no cover - solo se usa con la convolucional
        entrada = entrada.reshape(1, -1)

    activaciones = np.asarray(submodelo(entrada, training=False))[0]
    cantidad = activaciones.shape[-1]
    return _rejilla(
        [activaciones[:, :, indice] for indice in range(cantidad)],
        f"Mapas de características de {capa} ({cantidad})",
        columnas,
        cmap="viridis",
    )


# ---------------------------------------------------------------- regresión


def regresion(
    dominio: np.ndarray,
    real: np.ndarray,
    predicho: np.ndarray,
    consulta: float | None = None,
    titulo: str = "Entrada y salida",
) -> plt.Figure:
    """La curva real y la que aprendió la red, sobre el mismo eje."""
    figura, eje = plt.subplots(figsize=(5.2, 2.9))
    eje.plot(dominio.ravel(), np.asarray(real).ravel(), color="black", lw=1.6, label="real")
    eje.plot(
        dominio.ravel(),
        np.asarray(predicho).ravel(),
        color="#2563eb",
        lw=1.6,
        ls="--",
        label="red",
    )
    if consulta is not None:
        eje.axvline(float(consulta), color="#9ca3af", lw=0.9, ls=":")
    eje.set_xlabel("t", fontsize=8)
    eje.set_ylabel("y", fontsize=8)
    eje.set_title(titulo, fontsize=9)
    eje.tick_params(labelsize=7)
    eje.legend(fontsize=7, loc="best")
    figura.tight_layout()
    return figura


# ----------------------------------------------------------- series de tiempo


def entrada_serie(ventana: np.ndarray, titulo: str = "Entrada · ventana") -> plt.Figure:
    """Las muestras que recibe la red de series."""
    figura, eje = plt.subplots(figsize=(5.2, 2.2))
    eje.plot(np.asarray(ventana).ravel(), color=redes.COLOR_ENTRADA, lw=1.2)
    eje.set_title(titulo, fontsize=9)
    eje.set_xlabel("muestra", fontsize=8)
    eje.set_ylabel("valor", fontsize=8)
    eje.tick_params(labelsize=7)
    eje.grid(alpha=0.25)
    figura.tight_layout()
    return figura


def salida_serie(
    real: np.ndarray,
    predicho: np.ndarray,
    titulo: str = "Salida · pronóstico",
    color: str | None = None,
) -> plt.Figure:
    """El futuro real contra el que pronosticó la red."""
    figura, eje = plt.subplots(figsize=(5.2, 2.2))
    eje.plot(np.asarray(real).ravel(), color=redes.COLOR_REAL, lw=1.8, label="real")
    eje.plot(
        np.asarray(predicho).ravel(),
        color=color or "#2563eb",
        lw=1.4,
        ls="--",
        label="pronóstico",
    )
    eje.set_title(titulo, fontsize=9)
    eje.set_xlabel("muestra futura", fontsize=8)
    eje.set_ylabel("valor del sensor", fontsize=8)
    eje.tick_params(labelsize=7)
    eje.grid(alpha=0.25)
    eje.legend(fontsize=7, loc="best")
    figura.tight_layout()
    return figura
