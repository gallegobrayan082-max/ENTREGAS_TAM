"""Dónde hay dígitos: segmentación por bloques de tinta.

La idea es la del cuaderno de detección multidígito: la geometría decide
*DÓNDE* hay dígitos y la red decide *QUÉ* es cada uno. La tinta se parte por
columnas vacías y, dentro de cada grupo de columnas, por filas vacías. Dos
dígitos escritos uno al lado del otro caen en bloques distintos aunque sus
trazos se toquen de lado, que es lo que hace que un `34` salga como `3` y `4`
y no como un número.

Lo que este módulo **no** hace, y conviene saberlo: no hay ventana deslizante
ni clase `fondo`. Esas dos piezas del cuaderno existen porque allí el modelo
tenía once clases; aquí las dos redes de dígitos tienen diez y no pueden
rechazar un recorte. Por eso solo se clasifican bloques completos: si dos
dígitos se escriben uno encima de otro y quedan pegados en las dos
direcciones, se leen como uno solo.
"""

from __future__ import annotations

import numpy as np

from .imagenes import binarizar

Caja = tuple[int, int, int, int]
"""`(arriba, izquierda, abajo, derecha)`, con `abajo` y `derecha` fuera del corte."""

ALTURA_MINIMA = 0.35
"""Un bloque más bajo que esta fracción del bloque más alto es una mota."""


def _tramos(mascara: np.ndarray) -> list[tuple[int, int]]:
    """Los tramos contiguos donde la máscara es verdadera."""
    tramos: list[tuple[int, int]] = []
    inicio: int | None = None
    for posicion, activo in enumerate(mascara):
        if activo and inicio is None:
            inicio = posicion
        elif not activo and inicio is not None:
            tramos.append((inicio, posicion))
            inicio = None
    if inicio is not None:
        tramos.append((inicio, len(mascara)))
    return tramos


def bloques(gris: np.ndarray, corte: float | None = 0.5) -> list[Caja]:
    """Parte la tinta en bloques rectangulares separados por espacio vacío.

    El corte es 0.5 a propósito: es el mismo que usa `imagenes.caja_de_tinta`,
    así el bloque de un solo dígito coincide píxel a píxel con su caja de tinta.
    """
    tinta = binarizar(gris, corte)
    if not tinta.any():
        return []

    cajas: list[Caja] = []
    for izquierda, derecha in _tramos(tinta.any(axis=0)):
        franja = tinta[:, izquierda:derecha]
        for arriba, abajo in _tramos(franja.any(axis=1)):
            cajas.append((int(arriba), int(izquierda), int(abajo), int(derecha)))
    return cajas


def digitos(
    gris: np.ndarray,
    corte: float | None = 0.5,
    altura_minima: float = ALTURA_MINIMA,
) -> list[Caja]:
    """Los bloques que por su forma son dígitos, ordenados de izquierda a derecha.

    Un bloque mucho más bajo que el más alto de la imagen es una mota (un
    punto suelto del ratón), no un dígito.
    """
    cajas = bloques(gris, corte)
    if not cajas:
        return []

    mas_alto = max(abajo - arriba for arriba, _, abajo, _ in cajas)
    minimo = max(4, int(round(mas_alto * altura_minima)))
    utiles = [caja for caja in cajas if (caja[2] - caja[0]) >= minimo]
    return sorted(utiles, key=lambda caja: caja[1])
