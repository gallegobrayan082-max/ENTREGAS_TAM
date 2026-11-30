"""Entrena las redes y deja los artefactos listos para la app.

    .venv/bin/python -m nucleo.entrenar
    .venv/bin/python -m nucleo.entrenar --solo densa convolucional
    .venv/bin/python -m nucleo.entrenar --solo serie_dnn
    .venv/bin/python -m nucleo.entrenar --completo

Las redes de series entrenan una vez por señal: seno, coseno y aleatoria. Con
`--solo serie_dnn` se entrenan las tres señales de esa red; `--completo` cambia
la ventana 250/50 por la del cuaderno, 1000/200.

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

W_DEFECTO, P_DEFECTO = 250, 50
"""Ventana que entrena en minutos en CPU."""

W_COMPLETO, P_COMPLETO = 1000, 200
"""Ventana del cuaderno, solo con `--completo`."""

EPOCAS_SERIE = 100
"""Tope de épocas por red de series; la parada temprana suele cortar antes."""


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


# ------------------------------------------------------------------- series


def _entrada_serie(clave: str, x: np.ndarray) -> np.ndarray:
    """Las recurrentes piden `(n, w, 1)`; la densa recibe `(n, w)`."""
    if clave == "serie_dnn":
        return x
    return x[..., np.newaxis]


def _entrenar_series(
    epocas: dict, w: int, p: int, claves: set[str] | None = None
) -> dict[str, dict]:
    """Entrena las tres señales de cada red de series que toque."""
    _sembrar()
    fichas: dict[str, dict] = {}

    for base in catalogo.de_familia("series"):
        clave = base.clave
        if claves is not None and clave not in claves:
            continue

        print(f"{base.nombre} (w={w}, p={p})", flush=True)
        valores: dict[str, float] = {}
        parametros = 0

        for senal in catalogo.SENALES_SERIE:
            _, y = datos.senales()[senal]
            train, val, test, _, _ = datos.partir_serie(y)
            x_train, y_train = datos.ventanas(train, w, p)
            x_val, y_val = datos.ventanas(val, w, p)
            if len(x_train) == 0 or len(x_val) == 0:
                raise ValueError(
                    f"{clave}/{senal}: la ventana w={w}, p={p} no cabe en el "
                    "tramo de entrenamiento o validación."
                )

            modelo = base.constructor(w, p)
            modelo.compile(optimizer="adam", loss="mse")
            modelo.fit(
                _entrada_serie(clave, x_train),
                y_train,
                validation_data=(_entrada_serie(clave, x_val), y_val),
                epochs=epocas[clave],
                batch_size=32,
                callbacks=_callbacks(12),
                shuffle=False,
                verbose=0,
            )

            x_test, y_test = datos.ventanas(test, w, p)
            x_eval, y_eval = (x_test, y_test) if len(x_test) else (x_val, y_val)
            perdida = float(
                modelo.evaluate(_entrada_serie(clave, x_eval), y_eval, verbose=0)
            )

            modelo.save(str(catalogo.ruta_serie(clave, senal)))
            valores[senal] = perdida
            parametros = int(modelo.count_params())
            print(
                f"  guardado {catalogo.archivo_serie(clave, senal)} "
                f"(MSE {perdida:.6f})\n",
                flush=True,
            )

        fichas[clave] = {
            "familia": "series",
            "w": w,
            "p": p,
            "archivos": {
                senal: catalogo.archivo_serie(clave, senal)
                for senal in catalogo.SENALES_SERIE
            },
            "valores": valores,
            "valor": float(np.mean(list(valores.values()))),
            "unidades": "",
            "metrica": "error cuadrático en prueba",
            "parametros": parametros,
            "entrenado": date.today().isoformat(),
        }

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


def _escribir_catalogo(fichas: dict[str, dict]) -> None:
    contenido = {
        "generado": time.strftime("%Y-%m-%dT%H:%M:%S"),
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
        "--solo",
        nargs="*",
        default=None,
        metavar="CLAVE",
        help=(
            "entrena solo estas claves (densa, convolucional, lineal, coseno, "
            "serie_dnn, serie_rnn, serie_lstm, serie_gru)"
        ),
    )
    analizador.add_argument(
        "--completo",
        action="store_true",
        help=(
            "usa la ventana del cuaderno (w=1000, p=200) en las series; por "
            "defecto se usa 250/50 para entrenar en minutos en CPU"
        ),
    )
    return analizador.parse_args(argv)


def main(argv=None) -> int:
    opciones = _argumentos(argv)

    epocas = {
        "densa": 10,
        "convolucional": 4,
        "lineal": 100,
        "coseno": 200,
        "serie_dnn": EPOCAS_SERIE,
        "serie_rnn": EPOCAS_SERIE,
        "serie_lstm": EPOCAS_SERIE,
        "serie_gru": EPOCAS_SERIE,
    }
    w, p = (
        (W_COMPLETO, P_COMPLETO)
        if opciones.completo
        else (W_DEFECTO, P_DEFECTO)
    )

    pedidas = set(opciones.solo) if opciones.solo else None

    def toca(clave: str) -> bool:
        return pedidas is None or clave in pedidas

    claves_serie = {red.clave for red in catalogo.de_familia("series")}

    inicio = time.perf_counter()
    nuevas: dict[str, dict] = {}

    if toca("densa") or toca("convolucional"):
        nuevas.update(_entrenar_digitos(epocas, pedidas))
    if toca("lineal") or toca("coseno"):
        nuevas.update(_entrenar_regresion(epocas))
    if pedidas is None or pedidas & claves_serie:
        nuevas.update(_entrenar_series(epocas, w, p, pedidas))
    _escribir_catalogo(_fusionar(nuevas))
    print(f"listo en {(time.perf_counter() - inicio) / 60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
