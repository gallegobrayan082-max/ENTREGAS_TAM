"""Dashboard comparativo de redes neuronales.

    .venv/bin/python -m streamlit run app.py

Tres familias, ocho redes, un mismo lienzo por familia para que la comparación
sea justa:

- **Dígitos**: la densa y la convolucional reciben la *misma* imagen: una
  muestra de MNIST, una foto o un dígito dibujado en el lienzo. En todos los
  casos la entrada llega en blanco sobre negro, como MNIST.
- **Regresión**: la lineal y la del coseno reciben el *mismo* punto relativo.
- **Series**: DNN, RNN, LSTM y GRU reciben la *misma* ventana y pronostican el
  *mismo* futuro.

Cada panel dibuja su entrada y su salida y tiene un interruptor. Apagar una red
la saca del lienzo y de la tabla comparativa; las demás no se mueven.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

RAIZ = Path(__file__).resolve().parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from nucleo import catalogo, datos, graficas, imagenes, redes  # noqa: E402

try:  # el lienzo es un componente de terceros; sin él, la app sigue funcionando
    from streamlit_drawable_canvas import st_canvas
except ModuleNotFoundError:  # pragma: no cover - depende del entorno
    st_canvas = None

st.set_page_config(
    page_title="Comparador de redes neuronales",
    layout="wide",
)


# ------------------------------------------------------------------- cachés


@st.cache_resource(show_spinner=False)
def modelo(clave: str):
    """Cada red se carga una vez y se reutiliza entre sesiones."""
    return catalogo.cargar(clave)


@st.cache_data(show_spinner=False)
def tramos_de_series(ventana: int, horizonte: int, paso: int, n: int, semilla: int):
    return datos.partir_serie(
        serie=datos.serie_sintetica(n, semilla),
        ventana=ventana,
        horizonte=horizonte,
        paso=paso,
    )


# ------------------------------------------------------------------ helpers


def dibujar(figura: plt.Figure) -> None:
    """Pinta una figura y la cierra para no acumular memoria entre reruns."""
    st.pyplot(figura)
    plt.close(figura)


def cabecera(ficha: catalogo.Red) -> bool:
    """Título, interruptor y contrato de entrada/salida de un panel."""
    titulo, interruptor = st.columns([0.66, 0.34])
    titulo.markdown(f"#### {ficha.nombre}")
    activa = interruptor.toggle(
        "Activa", value=True, key=f"on_{ficha.clave}", help="Apágala para sacarla de la comparación"
    )
    st.caption(f"**Entrada:** {ficha.entrada}")
    st.caption(f"**Salida:** {ficha.salida}")
    if ficha.valor is not None:
        st.caption(f"**{ficha.metrica.capitalize()}:** {ficha.valor_texto}")
    return activa


def entrada_digito_para(clave: str, parche: np.ndarray) -> np.ndarray:
    """La forma que pide cada red de dígitos: vector aplanado o imagen."""
    if clave == "densa":
        return parche.reshape(1, -1)
    return parche.reshape(1, parche.shape[0], parche.shape[1], 1)


def _lienzo(columna) -> np.ndarray | None:
    """Lienzo para dibujar el dígito; ya sale con el trazo en blanco sobre negro."""
    if st_canvas is None:
        columna.warning(
            "Falta el componente del lienzo. Instálalo con "
            "`pip install -r requirements.txt` o elige otra entrada."
        )
        return None

    if "lienzo_version" not in st.session_state:
        st.session_state["lienzo_version"] = 0

    if columna.button("Limpiar lienzo", key="dig_limpiar"):
        st.session_state["lienzo_version"] += 1
        st.rerun()

    resultado = st_canvas(
        fill_color="rgba(255, 255, 255, 1)",
        stroke_width=18,
        stroke_color="#FFFFFF",
        background_color="#000000",
        height=280,
        width=280,
        drawing_mode="freedraw",
        key=f"dig_lienzo_{st.session_state['lienzo_version']}",
    )
    if resultado.image_data is None:
        return None

    trazo = imagenes.de_lienzo(resultado.image_data)
    if float(trazo.max()) <= 0.05:  # el lienzo sigue vacío
        return None
    return imagenes.preparar_desde_grises(trazo, invertir=False)


# ------------------------------------------------------------------ dígitos


def pestana_digitos() -> None:
    _, _, x_test, y_test = datos.mnist()

    with st.container(border=True):
        columna_origen, columna_entrada, columna_contraste = st.columns([0.34, 0.4, 0.26])
        origen = columna_origen.radio(
            "Entrada compartida",
            ["Dibujo propio", "Muestra de MNIST", "Imagen propia"],
            key="dig_origen",
            help=(
                "Las dos redes reciben exactamente este parche de 28×28, siempre "
                "con el trazo en blanco sobre fondo negro."
            ),
        )

        real: int | None = None
        parche: np.ndarray

        if origen == "Dibujo propio":
            dibujado = _lienzo(columna_entrada)
            if dibujado is None:
                # Relleno para que el panel no quede muerto antes del primer trazo.
                parche = x_test[0]
                real = int(y_test[0])
                columna_contraste.metric("Valor real", real)
                columna_contraste.caption(
                    "Todavía no dibujaste: se usa la muestra 1 de MNIST."
                )
                st.info("Dibuja en el lienzo para reemplazar la muestra de relleno.")
            else:
                parche = dibujado
                columna_contraste.metric("Valor real", "—")
                columna_contraste.caption(
                    "Dibuja con el ratón. El trazo sale blanco sobre negro, como MNIST."
                )
        elif origen == "Muestra de MNIST":
            indice = columna_entrada.slider(
                "Muestra de prueba", 1, len(x_test), 1, key="dig_indice"
            )
            parche = x_test[indice - 1]
            real = int(y_test[indice - 1])
            columna_contraste.metric("Valor real", real)
        else:
            archivo = columna_entrada.file_uploader(
                "Imagen con un dígito",
                type=["png", "jpg", "jpeg", "bmp", "webp"],
                key="dig_archivo",
            )
            sentido = columna_contraste.radio(
                "Contraste",
                ["Automático", "Fondo claro", "Fondo oscuro"],
                key="dig_contraste",
                help="Fuerza el sentido si la detección automática falla.",
            )
            invertir = {
                "Automático": None,
                "Fondo claro": True,
                "Fondo oscuro": False,
            }[sentido]

            if archivo is None:
                parche = x_test[0]
                real = int(y_test[0])
                st.info(
                    "Sube una imagen con un dígito. Mientras tanto se muestra "
                    "la primera muestra de MNIST."
                )
            else:
                try:
                    parche = imagenes.preparar_28x28(
                        Image.open(io.BytesIO(archivo.getvalue())), invertir
                    )
                except Exception as error:  # noqa: BLE001 - un archivo raro no es un fallo
                    st.error(f"No se pudo leer la imagen: {error}")
                    st.stop()

        st.caption(
            "Lo que recibe la red: 28×28, trazo claro (valor alto) sobre "
            "fondo negro (valor bajo), la misma convención de MNIST."
        )

    familia = catalogo.de_familia("digitos")
    columnas = st.columns(len(familia), gap="large")
    resultados = []

    for columna, base in zip(columnas, familia):
        ficha = catalogo.red(base.clave)
        with columna, st.container(border=True):
            if not cabecera(ficha):
                st.info("Red desactivada.")
                continue

            red = modelo(ficha.clave)
            probabilidades = np.asarray(
                red(entrada_digito_para(ficha.clave, parche), training=False)
            )[0]
            digito = int(np.argmax(probabilidades))
            confianza = float(probabilidades[digito])

            indicadores = st.columns(3)
            indicadores[0].metric("Predicción", digito)
            indicadores[1].metric("Confianza", f"{confianza:.1%}")
            indicadores[2].metric(
                "Exactitud",
                ficha.valor_texto,
                help="La de la ficha: medida sobre las 10 000 imágenes de prueba.",
            )

            entrada, salida = st.columns([0.42, 0.58])
            with entrada:
                dibujar(graficas.entrada_digito(parche, "Entrada · 28×28"))
            with salida:
                dibujar(graficas.probabilidades(probabilidades, digito))

            if ficha.clave == "convolucional":
                with st.expander("Filtros y mapas de características"):
                    st.markdown("**Filtros aprendidos por cada convolución**")
                    filtros_1, filtros_2 = st.columns(2)
                    with filtros_1:
                        dibujar(graficas.filtros(red, "convolucion_1", 8))
                    with filtros_2:
                        dibujar(graficas.filtros(red, "convolucion_2", 8))

                    st.markdown("**Mapas de características que activa esta imagen**")
                    mapas_1, mapas_2 = st.columns(2)
                    with mapas_1:
                        dibujar(graficas.mapas(red, parche, "convolucion_1", 8))
                    with mapas_2:
                        dibujar(graficas.mapas(red, parche, "convolucion_2", 8))

            resultados.append(
                {
                    "Red": ficha.nombre,
                    "Dígito": digito,
                    "Confianza": round(confianza, 4),
                    "Exactitud en prueba": (
                        round(ficha.valor, 4) if ficha.valor is not None else None
                    ),
                    "¿Acierta?": (
                        "—" if real is None else ("sí" if digito == real else "no")
                    ),
                }
            )

    if len(resultados) > 1:
        st.subheader("Comparación")
        st.dataframe(pd.DataFrame(resultados), hide_index=True, width="stretch")
        coinciden = len({fila["Dígito"] for fila in resultados}) == 1
        if real is not None and not coinciden:
            st.warning("Las redes activas no coinciden en el dígito.")
        elif coinciden:
            st.success("Las redes activas coinciden en el dígito.")


# ---------------------------------------------------------------- regresión


def pestana_regresion() -> None:
    with st.container(border=True):
        relativo = st.slider(
            "Punto de consulta compartido",
            -1.0,
            1.0,
            0.35,
            0.01,
            help=(
                "Es el mismo punto para las dos redes, pero cada una lo lleva a "
                "su dominio: la lineal a [-10, 10] y la del coseno a [-2, 2]."
            ),
        )

    familia = catalogo.de_familia("regresion")
    columnas = st.columns(len(familia), gap="large")
    resultados = []

    for columna, base in zip(columnas, familia):
        ficha = catalogo.red(base.clave)
        with columna, st.container(border=True):
            if not cabecera(ficha):
                st.info("Red desactivada.")
                continue

            if ficha.clave == "lineal":
                dominio, real = datos.datos_lineal()
                punto = relativo * 10.0
            else:
                dominio, real = datos.datos_coseno()
                punto = relativo * 2.0

            red = modelo(ficha.clave)
            curva = np.asarray(red(dominio, training=False))
            valor = float(
                np.asarray(red(np.array([[punto]], dtype="float32"), training=False))[0, 0]
            )
            real_en_punto = float(
                np.interp(punto, dominio.ravel(), real.ravel())
            )
            error = abs(valor - real_en_punto)

            indicadores = st.columns(3)
            indicadores[0].metric("Consulta", f"{punto:.2f}")
            indicadores[1].metric("Predicción", f"{valor:.3f}")
            indicadores[2].metric("Real", f"{real_en_punto:.3f}")

            dibujar(
                graficas.regresion(
                    dominio,
                    real,
                    curva,
                    consulta=punto,
                    titulo=f"{ficha.nombre}: real contra aprendida",
                )
            )
            st.caption(f"Error absoluto en el punto de consulta: {error:.4f}")

            resultados.append(
                {
                    "Red": ficha.nombre,
                    "Predicción": round(valor, 4),
                    "Real": round(real_en_punto, 4),
                    "Error": round(error, 4),
                    "Error cuadrático en prueba": (
                        round(ficha.valor, 6) if ficha.valor is not None else None
                    ),
                }
            )

    if len(resultados) > 1:
        st.subheader("Comparación")
        st.dataframe(pd.DataFrame(resultados), hide_index=True, width="stretch")


# ----------------------------------------------------------- series de tiempo


def pestana_series() -> None:
    config = catalogo.config_series()
    tramos = tramos_de_series(
        config["ventana"], config["horizonte"], config["paso"], config["n"], config["semilla"]
    )
    total = len(tramos["x_test"])
    if total < 1:
        st.error("La serie de prueba no alcanza para armar una ventana.")
        st.stop()

    with st.container(border=True):
        columna_ventana, columna_entrada, columna_horizonte = st.columns([0.44, 0.28, 0.28])
        indice = columna_ventana.slider("Ventana de prueba", 1, total, 1, key="serie_indice") - 1
        columna_ventana.caption("Sale del tramo de prueba: la red no la vio al entrenar.")
        columna_entrada.metric("Ventana de entrada", f"{config['ventana']} muestras")
        columna_horizonte.metric("Horizonte", f"{config['horizonte']} muestras")

    ventana = tramos["x_test"][indice]
    futuro = tramos["y_test"][indice]
    ventana_real = datos.desnormalizar(ventana, tramos["media"], tramos["desviacion"])
    futuro_real = datos.desnormalizar(futuro, tramos["media"], tramos["desviacion"])

    familia = catalogo.de_familia("series")
    columnas = st.columns(2, gap="large")
    resultados = []

    for posicion, base in enumerate(familia):
        ficha = catalogo.red(base.clave)
        with columnas[posicion % 2], st.container(border=True):
            if not cabecera(ficha):
                st.info("Red desactivada.")
                continue

            red = modelo(ficha.clave)
            entrada = datos.preparar_entrada_serie(ventana[np.newaxis], ficha.clave)
            pronostico = np.asarray(red(entrada, training=False))[0]
            pronostico = datos.desnormalizar(
                pronostico, tramos["media"], tramos["desviacion"]
            )
            mse = float(np.mean((pronostico - futuro_real) ** 2))

            indicadores = st.columns(2)
            indicadores[0].metric("MSE en esta ventana", f"{mse:.4f}")
            indicadores[1].metric(
                "MSE en prueba",
                ficha.valor_texto,
                help="Promedio sobre todas las ventanas de prueba.",
            )

            dibujar(graficas.entrada_serie(ventana_real, "Entrada · ventana de prueba"))
            dibujar(
                graficas.salida_serie(
                    futuro_real,
                    pronostico,
                    "Salida · pronóstico contra el futuro real",
                    redes.COLORES[ficha.clave],
                )
            )

            resultados.append(
                {
                    "Red": ficha.nombre,
                    "MSE en esta ventana": round(mse, 4),
                    "MSE en prueba": (
                        round(ficha.valor, 4) if ficha.valor is not None else None
                    ),
                }
            )

    if len(resultados) > 1:
        st.subheader("Comparación")
        tabla = pd.DataFrame(resultados).sort_values("MSE en esta ventana")
        st.dataframe(tabla, hide_index=True, width="stretch")
        mejor = tabla.iloc[0]["Red"]
        st.success(f"Mejor pronóstico en esta ventana: **{mejor}**.")


# -------------------------------------------------------------------- página

st.title("🧠 Comparador de redes neuronales")
st.write(
    "Ocho redes de los cuadernos, agrupadas por familia. Dentro de cada familia "
    "todas reciben **la misma entrada**, así que la comparación de salidas es "
    "justa. Cada panel se puede apagar por separado."
)

with st.sidebar:
    st.header("Cómo se usa")
    st.markdown(
        "- Elige la **entrada compartida** arriba de cada pestaña.\n"
        "- Cada panel muestra **entrada** y **salida** de su red.\n"
        "- El interruptor **Activa** saca la red del lienzo y de la tabla.\n"
        "- La convolucional guarda sus **filtros y mapas** en el desplegable."
    )
    st.divider()
    st.header("Estado de los modelos")
    for red in catalogo.redes_con_ficha():
        etiqueta = f"{red.nombre} — {red.valor_texto}"
        if red.activa:
            st.caption(f"{etiqueta} · listo")
        else:
            st.caption(f"{etiqueta} · sin entrenar")

if not catalogo.completo():
    faltan = ", ".join(catalogo.faltantes())
    st.error(
        "Faltan modelos entrenados: "
        f"{faltan}. Entrénalos antes de abrir el dashboard."
    )
    st.code(".venv/bin/python -m nucleo.entrenar", language="bash")
    st.stop()

pestanas = st.tabs(["Dígitos", "Regresión", "Series de tiempo"])
with pestanas[0]:
    pestana_digitos()
with pestanas[1]:
    pestana_regresion()
with pestanas[2]:
    pestana_series()
