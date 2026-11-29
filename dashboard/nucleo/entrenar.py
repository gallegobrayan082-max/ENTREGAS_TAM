"""Entrena las ocho redes y deja los artefactos listos para la app.

    .venv/bin/python -m nucleo.entrenar              # perfil rápido (minutos)
    .venv/bin/python -m nucleo.entrenar --completo   # ventana 1000/200 del cuaderno
    .venv/bin/python -m nucleo.entrenar --solo densa convolucional

La app no entrena nada: lee `artefactos/` y `artefactos/catalogo.json`. Si
falta un modelo, la app lo dice en pantalla en vez de fallar a medias.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import date

import numpy as np
import tensorflow as tf

from . import catalogo, datos, redes, rutas

SEMILLA = 42


class _Progreso(tf.keras.callbacks.Callback):
    """Una línea por época, legible en un archivo de bitácora."""

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        partes = [f"época {epoch + 1}"]
        for clave in ("loss", "val_loss", "val_accuracy"):
            if clave in logs:
                partes.append(f"{clave}={logs[clave]:.5f}")
        print("  " + " · ".join(partes), flush=True)


def _sembrar() -> None:
    np.random.seed(SEMILLA)
    tf.keras.utils.set_random_seed(SEMILLA)


def _callbacks(paciencia: int) -> list[tf.keras.callbacks.Callback]:
    return [
        _Progreso(),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=paciencia,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            patience=max(2, paciencia // 2),
            factor=0.5,
            min_lr=1e-5,
        ),
    ]


def _guardar(clave: str, modelo: tf.keras.Model, ficha: dict) -> dict:
    modelo.save(rutas.ruta_modelo(clave))
    ficha["parametros"] = int(modelo.count_params())
    ficha["entrenado"] = date.today().isoformat()
    print(
        f"  guardado {rutas.ruta_modelo(clave).name} "
        f"({ficha['parametros']:,} parámetros)\n",
        flush=True,
    )
    return ficha


# ------------------------------------------------------------------- dígitos


def _entrenar_digitos(epocas: dict, claves: set[str] | None = None) -> dict[str, dict]:
    """Entrena la densa y la convolucional; `claves` permite saltarse una."""
    _sembrar()
    x_train, y_train, x_test, y_test = datos.mnist()
    fichas: dict[str, dict] = {}

    def toca(clave: str) -> bool:
        return claves is None or clave in claves

    if toca("densa"):
        print("Red densa", flush=True)
        modelo = redes.densa()
        modelo.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        modelo.fit(
            x_train.reshape(-1, redes.PIXELES),
            y_train,
            epochs=epocas["densa"],
            batch_size=64,
            validation_split=0.1,
            callbacks=_callbacks(2),
            verbose=0,
        )
        perdida, exactitud = modelo.evaluate(
            x_test.reshape(-1, redes.PIXELES), y_test, verbose=0
        )
        fichas["densa"] = _guardar(
            "densa",
            modelo,
            {
                "valor": float(exactitud),
                "unidades": "%",
                "metrica": "exactitud en prueba",
                "perdida": float(perdida),
                "epocas": epocas["densa"],
            },
        )

    if toca("convolucional"):
        print("Red convolucional", flush=True)
        modelo = redes.convolucional()
        modelo.compile(
            optimizer="adam",
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"],
        )
        modelo.fit(
            x_train[..., np.newaxis],
            y_train,
            epochs=epocas["convolucional"],
            batch_size=128,
            validation_split=0.1,
            callbacks=_callbacks(2),
            verbose=0,
        )
        perdida, exactitud = modelo.evaluate(
            x_test[..., np.newaxis], y_test, verbose=0
        )
        fichas["convolucional"] = _guardar(
            "convolucional",
            modelo,
            {
                "valor": float(exactitud),
                "unidades": "%",
                "metrica": "exactitud en prueba",
                "perdida": float(perdida),
                "epocas": epocas["convolucional"],
            },
        )

    return fichas


# ---------------------------------------------------------------- regresión


def _entrenar_regresion(epocas: dict) -> dict[str, dict]:
    from sklearn.model_selection import train_test_split

    _sembrar()
    fichas = {}

    for clave, generador, nombre in (
        ("lineal", datos.datos_lineal, "Regresión lineal"),
        ("coseno", datos.datos_coseno, "Regresión coseno"),
    ):
        print(nombre, flush=True)
        x, y = generador()
        x_train, x_test, y_train, y_test = train_test_split(
            x, y, test_size=0.2, random_state=SEMILLA
        )
        modelo = catalogo.POR_CLAVE[clave].constructor()
        modelo.compile(optimizer="adam", loss="mse", metrics=["mae"])
        modelo.fit(
            x_train,
            y_train,
            epochs=epocas[clave],
            batch_size=32,
            validation_split=0.2,
            callbacks=_callbacks(4),
            verbose=0,
        )
        perdida, _ = modelo.evaluate(x_test, y_test, verbose=0)
        fichas[clave] = _guardar(
            clave,
            modelo,
            {
                "valor": float(perdida),
                "unidades": "",
                "metrica": "error cuadrático en prueba",
                "epocas": epocas[clave],
            },
        )
    return fichas


# ----------------------------------------------------------- series de tiempo


def _entrenar_series(config: dict, epocas: int) -> dict[str, dict]:
    _sembrar()
    tramos = datos.partir_serie(
        serie=datos.serie_sintetica(config["n"], config["semilla"]),
        ventana=config["ventana"],
        horizonte=config["horizonte"],
        paso=config["paso"],
    )
    fichas = {}

    for clave in ("serie_dnn", "serie_rnn", "serie_lstm", "serie_gru"):
        print(catalogo.POR_CLAVE[clave].nombre, flush=True)
        constructor = redes.constructor_serie(clave)
        modelo = constructor(config["ventana"], config["horizonte"])
        modelo.compile(optimizer="adam", loss="mse", metrics=["mae"])

        x_train = datos.preparar_entrada_serie(tramos["x_train"], clave)
        x_val = datos.preparar_entrada_serie(tramos["x_val"], clave)
        x_test = datos.preparar_entrada_serie(tramos["x_test"], clave)

        modelo.fit(
            x_train,
            tramos["y_train"],
            validation_data=(x_val, tramos["y_val"]),
            epochs=epocas,
            batch_size=16,
            shuffle=False,
            callbacks=_callbacks(6),
            verbose=0,
        )

        pronostico = np.asarray(modelo(x_test, training=False))
        real = datos.desnormalizar(
            tramos["y_test"], tramos["media"], tramos["desviacion"]
        )
        predicho = datos.desnormalizar(
            pronostico, tramos["media"], tramos["desviacion"]
        )
        mse = float(np.mean((real - predicho) ** 2))

        fichas[clave] = _guardar(
            clave,
            modelo,
            {
                "valor": mse,
                "unidades": "",
                "metrica": "error cuadrático en prueba (unidades del sensor)",
                "epocas": epocas,
                "ventana": config["ventana"],
                "horizonte": config["horizonte"],
            },
        )
    return fichas


# ------------------------------------------------------------------ catálogo


def _fusionar(nuevas: dict[str, dict]) -> dict[str, dict]:
    """Conserva la ficha de las redes que esta corrida no volvió a entrenar."""
    existentes = {}
    if rutas.CATALOGO.is_file():
        try:
            existentes = json.loads(rutas.CATALOGO.read_text(encoding="utf-8")).get(
                "redes", {}
            )
        except (json.JSONDecodeError, OSError):
            existentes = {}
    existentes.update(nuevas)
    return existentes


def _config_vigente(config: dict, series_entrenadas: bool) -> dict:
    """No pisa la configuración de series si esta corrida no las entrenó."""
    if series_entrenadas or not rutas.CATALOGO.is_file():
        return config
    try:
        previa = json.loads(rutas.CATALOGO.read_text(encoding="utf-8")).get("series")
    except (json.JSONDecodeError, OSError):
        return config
    return previa or config


def _escribir_catalogo(
    fichas: dict[str, dict], config: dict, series_entrenadas: bool
) -> None:
    contenido = {
        "generado": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "series": _config_vigente(config, series_entrenadas),
        "redes": fichas,
    }
    rutas.CATALOGO.parent.mkdir(parents=True, exist_ok=True)
    rutas.CATALOGO.write_text(
        json.dumps(contenido, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"catálogo escrito en {rutas.CATALOGO}", flush=True)


def _argumentos(argv=None):
    analizador = argparse.ArgumentParser(description=__doc__)
    analizador.add_argument(
        "--completo",
        action="store_true",
        help="ventana 1000/200 y más épocas, como el cuaderno (tarda horas en CPU)",
    )
    analizador.add_argument(
        "--solo",
        nargs="*",
        default=None,
        metavar="CLAVE",
        help="entrena solo estas claves (densa, convolucional, lineal, coseno, serie_*)",
    )
    return analizador.parse_args(argv)


def main(argv=None) -> int:
    opciones = _argumentos(argv)

    if opciones.completo:
        config = {
            "ventana": redes.VENTANA_CUADERNO,
            "horizonte": redes.HORIZONTE_CUADERNO,
            "paso": 200,
            "n": 40000,
            "semilla": SEMILLA,
        }
        epocas = {"densa": 30, "convolucional": 10, "lineal": 100, "coseno": 300}
        epocas_series = 60
    else:
        config = {
            "ventana": redes.VENTANA,
            "horizonte": redes.HORIZONTE,
            "paso": redes.PASO,
            "n": datos.SERIE_N,
            "semilla": SEMILLA,
        }
        epocas = {"densa": 10, "convolucional": 4, "lineal": 100, "coseno": 200}
        epocas_series = 25

    pedidas = set(opciones.solo) if opciones.solo else None

    def toca(clave: str) -> bool:
        return pedidas is None or clave in pedidas

    inicio = time.perf_counter()
    nuevas: dict[str, dict] = {}

    if toca("densa") or toca("convolucional"):
        nuevas.update(_entrenar_digitos(epocas, pedidas))
    if toca("lineal") or toca("coseno"):
        nuevas.update(_entrenar_regresion(epocas))
    series_entrenadas = any(
        toca(clave) for clave in ("serie_dnn", "serie_rnn", "serie_lstm", "serie_gru")
    )
    if series_entrenadas:
        nuevas.update(_entrenar_series(config, epocas_series))

    _escribir_catalogo(_fusionar(nuevas), config, series_entrenadas)
    print(f"listo en {(time.perf_counter() - inicio) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
