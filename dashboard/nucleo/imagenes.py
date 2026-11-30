"""De una foto, un lienzo o un dibujo al parche de 28×28 que esperan las redes.

Contrato de entrada de las redes: **el número siempre llega en blanco sobre
fondo negro**, igual que MNIST. El origen puede ser una muestra de MNIST, una
imagen con fondo blanco o negro, o el lienzo donde el usuario dibuja; en todos
los casos `preparar_*` entrega trazo claro sobre fondo oscuro.

Para quien sube una imagen, el requisito del cuaderno es reconocer el dígito
**con fondo blanco o con fondo negro**. Eso se resuelve en dos pasos: decidir
cuál es el fondo y dejar el trazo como valor alto, y después encuadrar el
dígito en el lienzo de 28×28 igual que MNIST (trazo de 20 píxeles, centrado).

La lógica de inversión usa tres señales, de la más segura a la menos: el marco
de la imagen, la mediana global y, si el marco no dice nada, qué clase del
umbral de Otsu es la minoritaria (la tinta siempre es la clase pequeña).
"""

from __future__ import annotations

import numpy as np
from PIL import Image

LADO = 28
LADO_INTERIOR = 20


def a_grises(imagen: Image.Image) -> np.ndarray:
    """Escala de grises en `[0, 1]` como `float32`."""
    if imagen.mode != "L":
        imagen = imagen.convert("L")
    return np.asarray(imagen, dtype=np.float32) / 255.0


def de_lienzo(rgba: np.ndarray) -> np.ndarray:
    """El lienzo RGBA (fondo negro, trazo blanco) como gris en `[0, 1]`.

    El lienzo ya viene en la convención de MNIST, así que no hay que invertir
    nada: el blanco del trazo queda en 1 y el negro del fondo en 0.
    """
    datos = np.asarray(rgba, dtype=np.float32)
    if datos.ndim == 3:
        datos = datos[..., :3].mean(axis=2)
    return np.clip(datos / 255.0, 0.0, 1.0)


def niveles_de_intensidad(gris: np.ndarray) -> np.ndarray:
    """Lleva la imagen de `[0, 1]` a niveles enteros de 0 a 255.

    El umbral y la binarización tienen que usar **la misma** cuantización; si
    el histograma se calcula en enteros y la comparación se hace en flotante,
    el nivel del corte se cuela en la clase equivocada por medio nivel.
    """
    return np.clip(np.rint(gris * 255.0), 0, 255).astype(np.int32)


def umbral_otsu(gris: np.ndarray) -> float:
    """El corte que mejor separa dos clases de intensidad, en `[0, 1]`."""
    histograma = np.bincount(
        niveles_de_intensidad(gris).ravel(), minlength=256
    ).astype(np.float64)
    total = histograma.sum()
    if total == 0:
        return 0.5

    probabilidad = histograma / total
    valores = np.arange(256, dtype=np.float64)
    media_total = float((probabilidad * valores).sum())

    mejor_corte, mejor_varianza = 127, -1.0
    peso_fondo = 0.0
    suma_fondo = 0.0
    for corte in range(256):
        peso_fondo += probabilidad[corte]
        suma_fondo += probabilidad[corte] * corte
        peso_frente = 1.0 - peso_fondo
        if peso_fondo <= 0.0 or peso_frente <= 0.0:
            continue
        media_fondo = suma_fondo / peso_fondo
        media_frente = (media_total - suma_fondo) / peso_frente
        varianza = peso_fondo * peso_frente * (media_fondo - media_frente) ** 2
        if varianza > mejor_varianza:
            mejor_varianza = varianza
            mejor_corte = corte
    return mejor_corte / 255.0


def binarizar(gris: np.ndarray, corte: float | None = None) -> np.ndarray:
    """Máscara booleana de la tinta, en la misma cuantización del umbral."""
    limite = umbral_otsu(gris) * 255.0 if corte is None else corte * 255.0
    return niveles_de_intensidad(gris) > limite


def invertir_si_fondo_claro(gris: np.ndarray) -> np.ndarray:
    """Deja el trazo como valor alto, que es la convención de MNIST."""
    if gris.size == 0 or min(gris.shape) < 2:
        return gris

    marco = np.concatenate([gris[0, :], gris[-1, :], gris[:, 0], gris[:, -1]])
    mediana_marco = float(np.median(marco))
    mediana_imagen = float(np.median(gris))

    if mediana_marco > mediana_imagen + 0.15:
        return 1.0 - gris
    if mediana_marco < mediana_imagen - 0.15:
        return gris

    corte = umbral_otsu(gris)
    altos = int(binarizar(gris, corte).sum())
    bajos = int(gris.size - altos)
    if altos > bajos:
        return 1.0 - gris
    return gris


def caja_de_tinta(gris: np.ndarray, corte: float = 0.5) -> tuple[int, int, int, int] | None:
    """El rectángulo que contiene la tinta, o `None` si la imagen está vacía."""
    binaria = binarizar(gris, corte)
    if not binaria.any():
        return None
    filas = np.where(binaria.any(axis=1))[0]
    columnas = np.where(binaria.any(axis=0))[0]
    return (
        int(filas[0]),
        int(columnas[0]),
        int(filas[-1]) + 1,
        int(columnas[-1]) + 1,
    )


def _escalar_al_lienzo(parche: np.ndarray) -> np.ndarray:
    """Encaja el recorte en 20×20 y lo centra en el lienzo de 28×28."""
    alto, ancho = parche.shape
    escala = LADO_INTERIOR / max(alto, ancho)
    nuevo_alto = max(1, int(round(alto * escala)))
    nuevo_ancho = max(1, int(round(ancho * escala)))

    imagen = Image.fromarray((np.clip(parche, 0, 1) * 255).astype(np.uint8))
    imagen = imagen.resize((nuevo_ancho, nuevo_alto), Image.Resampling.LANCZOS)

    lienzo = np.zeros((LADO, LADO), dtype=np.float32)
    arriba = (LADO - nuevo_alto) // 2
    izquierda = (LADO - nuevo_ancho) // 2
    lienzo[arriba : arriba + nuevo_alto, izquierda : izquierda + nuevo_ancho] = (
        np.asarray(imagen, dtype=np.float32) / 255.0
    )
    return lienzo


def parche_de_caja(gris: np.ndarray, caja: tuple[int, int, int, int]) -> np.ndarray:
    """Recorta una caja y la encaja en el parche 28×28 de MNIST (trazo de 20)."""
    arriba, izquierda, abajo, derecha = caja
    return _escalar_al_lienzo(gris[arriba:abajo, izquierda:derecha])


def preparar_desde_grises(
    gris: np.ndarray, invertir: bool | None = None
) -> np.ndarray:
    """De gris en `[0, 1]` al parche de 28×28 con **trazo claro sobre fondo oscuro**.

    `invertir` fuerza el sentido del contraste. Con `None` se decide solo, salvo
    que la fuente ya venga en la convención de MNIST (el lienzo), donde se pasa
    `False` a propósito.
    """
    gris = np.clip(np.asarray(gris, dtype=np.float32), 0.0, 1.0)
    if invertir is True:
        gris = 1.0 - gris
    elif invertir is None:
        gris = invertir_si_fondo_claro(gris)

    caja = caja_de_tinta(gris)
    if caja is None:
        return np.zeros((LADO, LADO), dtype=np.float32)

    return parche_de_caja(gris, caja)


def preparar_28x28(imagen: Image.Image, invertir: bool | None = None) -> np.ndarray:
    """Convierte una imagen cualquiera al parche de 28×28 que esperan las redes.

    `invertir` fuerza el sentido del contraste cuando la detección automática no
    acierta (por ejemplo, una foto muy recortada). Con `None` se decide solo.
    """
    return preparar_desde_grises(a_grises(imagen), invertir)
