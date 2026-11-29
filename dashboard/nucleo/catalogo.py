"""Catálogo de redes: qué existe, qué recibe, qué devuelve y cómo se carga.

La ficha de cada red vive en `artefactos/catalogo.json`, que escribe el
entrenador. Así la interfaz no sabe nada de arquitecturas: pregunta al catálogo
y dibuja lo que le digan. Soltar una red nueva es agregar su entrada al JSON y
su `.keras` a la carpeta.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Callable

import tensorflow as tf

from . import redes, rutas

FAMILIAS = {
    "digitos": "Dígitos escritos a mano",
    "regresion": "Regresión de una función",
    "series": "Series de tiempo",
}


@dataclass(frozen=True)
class Red:
    """Una red del catálogo, con lo que la interfaz necesita para mostrarla."""

    clave: str
    nombre: str
    familia: str
    entrada: str
    salida: str
    constructor: Callable[..., tf.keras.Model]
    metrica: str = ""
    unidades: str = ""
    notas: str = ""
    ficha: dict = field(default_factory=dict)

    @property
    def activa(self) -> bool:
        """Si el artefacto entrenado está en disco."""
        return rutas.existe_modelo(self.clave)

    @property
    def valor(self):
        """La métrica de la ficha (exactitud o MSE), si se entrenó."""
        return self.ficha.get("valor")

    @property
    def valor_texto(self) -> str:
        """La métrica ya formateada para la interfaz."""
        valor = self.valor
        if valor is None:
            return "sin entrenar"
        if self.unidades == "%":
            return f"{valor:.2%}"
        return f"{valor:.4f}"


REDES: tuple[Red, ...] = (
    Red(
        clave="densa",
        nombre="Red densa",
        familia="digitos",
        entrada="vector de 784 (imagen de 28×28 aplanada)",
        salida="10 probabilidades, una por dígito",
        constructor=redes.densa,
        metrica="exactitud en prueba",
        unidades="%",
        notas="Perceptrón multicapa 784-64-64-10, cuaderno scratchpad_General.",
    ),
    Red(
        clave="convolucional",
        nombre="Red convolucional",
        familia="digitos",
        entrada="imagen de 28×28×1",
        salida="10 probabilidades, una por dígito",
        constructor=redes.convolucional,
        metrica="exactitud en prueba",
        unidades="%",
        notas="Conv2D 32 y 64 con pooling, cuaderno de perceptrones.",
    ),
    Red(
        clave="lineal",
        nombre="Regresión lineal",
        familia="regresion",
        entrada="un instante t",
        salida="el valor de la recta y = 3t + 1",
        constructor=redes.lineal,
        metrica="error cuadrático en prueba",
        notas="Una sola neurona lineal.",
    ),
    Red(
        clave="coseno",
        nombre="Regresión coseno",
        familia="regresion",
        entrada="un instante t",
        salida="el valor de cos(2π·2·t)",
        constructor=redes.coseno,
        metrica="error cuadrático en prueba",
        notas="Tres capas ocultas de 64 neuronas.",
    ),
    Red(
        clave="serie_dnn",
        nombre="Serie · DNN",
        familia="series",
        entrada="ventana de muestras",
        salida="las siguientes muestras del sensor",
        constructor=redes.serie_dnn,
        metrica="error cuadrático en prueba",
        notas="Densa sobre la ventana entera.",
    ),
    Red(
        clave="serie_rnn",
        nombre="Serie · RNN",
        familia="series",
        entrada="ventana de muestras",
        salida="las siguientes muestras del sensor",
        constructor=redes.serie_rnn,
        metrica="error cuadrático en prueba",
        notas="SimpleRNN de 32 unidades.",
    ),
    Red(
        clave="serie_lstm",
        nombre="Serie · LSTM",
        familia="series",
        entrada="ventana de muestras",
        salida="las siguientes muestras del sensor",
        constructor=redes.serie_lstm,
        metrica="error cuadrático en prueba",
        notas="LSTM de 32 unidades.",
    ),
    Red(
        clave="serie_gru",
        nombre="Serie · GRU",
        familia="series",
        entrada="ventana de muestras",
        salida="las siguientes muestras del sensor",
        constructor=redes.serie_gru,
        metrica="error cuadrático en prueba",
        notas="GRU de 32 unidades.",
    ),
)

POR_CLAVE = {red.clave: red for red in REDES}
"""Acceso directo por clave."""


def de_familia(familia: str) -> list[Red]:
    """Las redes de una familia, en el orden del catálogo."""
    return [red for red in REDES if red.familia == familia]


def _leer_json() -> dict:
    if not rutas.CATALOGO.is_file():
        return {}
    try:
        return json.loads(rutas.CATALOGO.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {}


@lru_cache(maxsize=1)
def _fichas() -> dict[str, dict]:
    return _leer_json().get("redes", {})


def red(clave: str) -> Red:
    """La red con su ficha ya cargada."""
    base = POR_CLAVE[clave]
    ficha = _fichas().get(clave, {})
    return Red(
        clave=base.clave,
        nombre=base.nombre,
        familia=base.familia,
        entrada=base.entrada,
        salida=base.salida,
        constructor=base.constructor,
        metrica=base.metrica,
        unidades=base.unidades,
        notas=base.notas,
        ficha=ficha,
    )


def redes_con_ficha() -> list[Red]:
    """Todas las redes, cada una con lo que el entrenador dejó escrito."""
    return [red(clave) for clave in POR_CLAVE]


def config_series() -> dict:
    """Ventana, horizonte y serie con la que se entrenaron las redes de series.

    Se lee del JSON para que la interfaz se adapte sola si algún día se
    reentrena con `--completo` (ventana 1000, horizonte 200).
    """
    config = _leer_json().get("series", {})
    return {
        "ventana": int(config.get("ventana", redes.VENTANA)),
        "horizonte": int(config.get("horizonte", redes.HORIZONTE)),
        "paso": int(config.get("paso", redes.PASO)),
        "n": int(config.get("n", 16000)),
        "semilla": int(config.get("semilla", 42)),
    }


def completo() -> bool:
    """Si están los ocho artefactos. Si falta alguno, la app avisa y no miente."""
    return all(red.activa for red in REDES)


def faltantes() -> list[str]:
    return [red.clave for red in REDES if not red.activa]


def cargar(clave: str) -> tf.keras.Model:
    """Carga el modelo entrenado. Sin `compile`: aquí solo se predice."""
    return tf.keras.models.load_model(rutas.ruta_modelo(clave), compile=False)
