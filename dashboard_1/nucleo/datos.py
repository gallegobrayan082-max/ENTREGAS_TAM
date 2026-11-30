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


# ------------------------------------------------------------------- series

SENALES = {
    "Seno": "seno",
    "Coseno": "coseno",
    "Aleatoria": "aleatoria",
}
"""Nombre legible de cada señal y su clave interna."""

FRECUENCIA = 2.0
"""Frecuencia de las ondas seno y coseno, en hercios."""

MUESTREO = 1000.0
"""Muestras por segundo de las ondas seno y coseno."""

MUESTRAS_ALEATORIA = 40000
"""Longitud de la serie sintética del cuaderno."""

SEMILLA = 42
"""Semilla fija para que la serie aleatoria se repita en cada ejecución."""


@lru_cache(maxsize=1)
def senales() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Las tres señales del cuaderno, sin normalizar, listas para partir.

    Se cachean porque la serie aleatoria cuesta generarla y porque entrenador y
    dashboard deben ver exactamente los mismos valores. La semilla se fija aquí
    para que el ruido no cambie entre sesiones.
    """
    t = np.arange(-2, 2, 1 / MUESTREO)
    seno = np.sin(2 * np.pi * FRECUENCIA * t).astype("float32")
    coseno = np.cos(2 * np.pi * FRECUENCIA * t).astype("float32")

    np.random.seed(SEMILLA)
    n = MUESTRAS_ALEATORIA
    instante = np.arange(n)
    tendencia = 0.000025 * instante
    ciclo_lento = 0.6 * np.sin(2 * np.pi * instante / 2400)
    ciclo_rapido = 0.15 * np.sin(2 * np.pi * instante / 450)
    ruido = 0.025 * np.random.randn(n)
    aleatoria = (
        20 + tendencia + ciclo_lento + ciclo_rapido + ruido
    ).astype("float32")

    return {
        "seno": (t, seno),
        "coseno": (t, coseno),
        "aleatoria": (instante, aleatoria),
    }


def partir_serie(
    y: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Parte una señal en 70/15/15 cronológico y la normaliza.

    La media y la desviación salen solo del tramo de entrenamiento; usar la
    señal completa filtraría información del futuro en el pasado. Devuelve los
    tres tramos normalizados y las dos estadísticas para poder desnormalizar.
    """
    senal = np.asarray(y, dtype="float32").ravel()
    n = senal.shape[0]
    limite_train = int(n * 0.70)
    limite_val = int(n * 0.85)

    train = senal[:limite_train]
    val = senal[limite_train:limite_val]
    test = senal[limite_val:]

    media = float(train.mean())
    desviacion = float(train.std()) or 1.0

    def normalizar(parte: np.ndarray) -> np.ndarray:
        return ((parte - media) / desviacion).astype("float32")

    return normalizar(train), normalizar(val), normalizar(test), media, desviacion


def ventanas(
    senal: np.ndarray, w: int, p: int, paso: int = 50
) -> tuple[np.ndarray, np.ndarray]:
    """Recorta `(X, Y)` como `crear_ventanas` del cuaderno.

    Cada fila de `X` son `w` muestras pasadas y la de `Y` las `p` siguientes.
    Se avanza de `paso` en `paso` para no repetir casi la misma ventana.
    """
    senal = np.asarray(senal, dtype="float32").ravel()
    entradas: list[np.ndarray] = []
    objetivos: list[np.ndarray] = []

    for i in range(0, len(senal) - w - p + 1, paso):
        entradas.append(senal[i : i + w])
        objetivos.append(senal[i + w : i + w + p])

    if not entradas:
        return (
            np.empty((0, w), dtype="float32"),
            np.empty((0, p), dtype="float32"),
        )
    return (
        np.asarray(entradas, dtype="float32"),
        np.asarray(objetivos, dtype="float32"),
    )


def desnormalizar(
    valores: np.ndarray, media: float, desviacion: float
) -> np.ndarray:
    """Devuelve un tramo normalizado a la escala original de la señal."""
    valores = np.asarray(valores, dtype="float64")
    return (valores * float(desviacion) + float(media)).astype("float32")
