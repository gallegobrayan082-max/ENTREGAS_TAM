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


def probabilidades(
    filas: list[np.ndarray] | np.ndarray,
    etiquetas: list[str] | None = None,
    titulo: str = "Salida · probabilidad por dígito",
) -> plt.Figure:
    """La salida de las redes de dígitos: una fila de barras por dígito leído."""
    valores = [np.asarray(fila, dtype=float).ravel() for fila in filas]
    if not valores:
        raise ValueError("no hay probabilidades que dibujar")
    if etiquetas is None:
        etiquetas = [f"dígito {indice + 1}" for indice in range(len(valores))]

    figura, ejes = plt.subplots(
        len(valores), 1, figsize=(4.4, 1.9 + 1.0 * len(valores)), squeeze=False
    )
    ejes = ejes.ravel()
    for eje, fila, etiqueta in zip(ejes, valores, etiquetas):
        elegido = int(fila.argmax())
        colores = ["#d1d5db"] * len(fila)
        colores[elegido] = "#2563eb"
        eje.bar(np.arange(len(fila)), fila, color=colores)
        eje.set_xticks(np.arange(len(fila)))
        eje.set_xlim(-0.6, len(fila) - 0.4)
        eje.set_ylim(0, 1.02)
        eje.set_ylabel("prob.", fontsize=7)
        eje.set_title(f"{etiqueta} → {elegido} ({fila[elegido]:.1%})", fontsize=8)
        eje.tick_params(labelsize=6)
    ejes[-1].set_xlabel("dígito", fontsize=8)
    figura.suptitle(titulo, fontsize=9)
    figura.tight_layout()
    return figura


def lienzo_segmentado(
    vista: np.ndarray,
    cajas: list[tuple[int, int, int, int]],
    etiquetas: list[str],
    titulo: str = "Entrada · lo que dibujaste",
) -> plt.Figure:
    """El dibujo completo con la caja y la lectura de cada dígito detectado."""
    figura, eje = plt.subplots(figsize=(3.2, 3.2))
    eje.imshow(np.asarray(vista), cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    for (arriba, izquierda, abajo, derecha), etiqueta in zip(cajas, etiquetas):
        eje.add_patch(
            plt.Rectangle(
                (izquierda, arriba),
                derecha - izquierda,
                abajo - arriba,
                fill=False,
                edgecolor="#22c55e",
                lw=1.6,
            )
        )
        eje.text(
            izquierda + 1,
            arriba + 1,
            etiqueta,
            color="#22c55e",
            fontsize=11,
            fontweight="bold",
            va="top",
        )
    eje.set_title(titulo, fontsize=9)
    eje.axis("off")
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


# ------------------------------------------------------------------- series


def serie_entrada(
    t: np.ndarray, ventana: np.ndarray, titulo: str = "Entrada · ventana"
) -> plt.Figure:
    """La ventana de muestras que recibe la red de series."""
    figura, eje = plt.subplots(figsize=(5.2, 2.6))
    eje.plot(
        np.asarray(t).ravel(),
        np.asarray(ventana).ravel(),
        color="#2563eb",
        lw=1.5,
    )
    eje.set_xlabel("muestra", fontsize=8)
    eje.set_ylabel("valor", fontsize=8)
    eje.set_title(titulo, fontsize=9)
    eje.tick_params(labelsize=7)
    figura.tight_layout()
    return figura


def serie_salida(
    t_futuro: np.ndarray,
    real: np.ndarray,
    predicciones: dict[str, np.ndarray],
    titulo: str = "Salida · pronóstico",
) -> plt.Figure:
    """La señal real futura y una curva por red, en el mismo eje.

    `predicciones` viene indexado por el nombre de la red para que la app solo
    tenga que reunir lo que devolvió cada panel.
    """
    figura, eje = plt.subplots(figsize=(5.8, 2.9))
    tiempo = np.asarray(t_futuro).ravel()
    eje.plot(tiempo, np.asarray(real).ravel(), color="black", lw=2.0, label="real")

    paleta = plt.get_cmap(PALETA)
    for indice, (nombre, valores) in enumerate(predicciones.items()):
        color = redes.COLORES.get(nombre) or paleta(indice % paleta.N)
        eje.plot(
            tiempo,
            np.asarray(valores).ravel(),
            color=color,
            lw=1.4,
            ls="--",
            alpha=0.9,
            label=nombre,
        )

    eje.set_xlabel("muestra", fontsize=8)
    eje.set_ylabel("valor", fontsize=8)
    eje.set_title(titulo, fontsize=9)
    eje.tick_params(labelsize=7)
    if predicciones:
        eje.legend(fontsize=7, loc="best")
    figura.tight_layout()
    return figura
