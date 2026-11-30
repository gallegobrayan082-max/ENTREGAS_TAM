"""Dashboard comparativo de redes neuronales.

    .venv/bin/python -m streamlit run app.py

Tres familias, ocho redes, una misma entrada por familia para que la comparación
sea justa:

- **Dígitos**: la densa y la convolucional reciben la *misma* imagen: una
  muestra de MNIST, una foto o lo que dibujes en el lienzo. En todos los casos
  la entrada llega en blanco sobre negro, como MNIST, y si hay varios números
  cada red lee cada bloque de tinta por separado.
- **Regresión**: la lineal y la del coseno reciben el *mismo* punto relativo.
- **Series de tiempo**: la DNN, la RNN, la LSTM y la GRU reciben la *misma*
  ventana de la *misma* señal, elegida entre seno, coseno y la serie sintética
  con ruido del cuaderno, y pronostican el mismo horizonte.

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

from nucleo import catalogo, datos, graficas, imagenes, segmentacion  # noqa: E402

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


# ------------------------------------------------------------------ helpers


def dibujar(figura: plt.Figure) -> None:
    """Pinta una figura y la cierra para no acumular memoria entre reruns."""
    st.pyplot(figura)
    plt.close(figura)


def cabecera(ficha: catalogo.Red, mostrar_metrica: bool = True) -> bool:
    """Título, interruptor y contrato de entrada/salida de un panel.

    En series la métrica de la ficha es la media de las tres señales, así que
    el panel la oculta y muestra la de la señal elegida.
    """
    titulo, interruptor = st.columns([0.66, 0.34])
    titulo.markdown(f"#### {ficha.nombre}")
    activa = interruptor.toggle(
        "Activa", value=True, key=f"on_{ficha.clave}", help="Apágala para sacarla de la comparación"
    )
    st.caption(f"**Entrada:** {ficha.entrada}")
    st.caption(f"**Salida:** {ficha.salida}")
    if mostrar_metrica and ficha.valor is not None:
        st.caption(f"**{ficha.metrica.capitalize()}:** {ficha.valor_texto}")
    return activa


def entrada_digito_para(clave: str, parche: np.ndarray) -> np.ndarray:
    """La forma que pide cada red de dígitos: vector aplanado o imagen."""
    if clave == "densa":
        return parche.reshape(1, -1)
    return parche.reshape(1, parche.shape[0], parche.shape[1], 1)


def _lienzo(columna) -> np.ndarray | None:
    """El lienzo dibujado, en gris `[0, 1]` y con el trazo blanco sobre negro.

    Devuelve la imagen completa (no un parche): segmentarla en dígitos es cosa
    de `nucleo.segmentacion`, porque aquí puede haber varios números.
    """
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
    return trazo


@st.cache_resource(show_spinner=False)
def modelo_serie(clave: str, senal: str):
    """Un artefacto por red y señal; se carga una vez por sesión."""
    return catalogo.cargar(clave, senal)


def _ventana_y_horizonte() -> tuple[int, int]:
    """La ventana y el horizonte con los que se entrenó la familia de series."""
    ficha = catalogo.de_familia("series")[0].ficha
    return int(ficha.get("w", 250)), int(ficha.get("p", 50))


@st.cache_data(show_spinner=False)
def ventanas_de_prueba(senal: str) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Las ventanas del tramo de prueba de una señal, ya normalizadas.

    Se cachean por señal porque partir y ventanear la serie aleatoria en cada
    rerun sería trabajo repetido para el mismo resultado.
    """
    w, p = _ventana_y_horizonte()
    _, y = datos.senales()[senal]
    _, _, test, media, desviacion = datos.partir_serie(y)
    entradas, objetivos = datos.ventanas(test, w, p)
    return entradas, objetivos, media, desviacion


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
        vista: np.ndarray
        cajas: list[segmentacion.Caja]

        if origen == "Dibujo propio":
            dibujado = _lienzo(columna_entrada)
            if dibujado is None:
                # Relleno: la muestra 1 de MNIST ampliada al lienzo, para que el
                # panel no quede muerto antes del primer trazo.
                vista = np.repeat(np.repeat(x_test[0], 10, axis=0), 10, axis=1)
                real = int(y_test[0])
                columna_contraste.metric("Valor real", real)
                columna_contraste.caption(
                    "Todavía no dibujaste: se usa la muestra 1 de MNIST."
                )
                st.info(
                    "Dibuja en el lienzo. Si escribes **34**, cada red lee un 3 y un 4."
                )
            else:
                vista = dibujado
                columna_contraste.metric("Valor real", "—")
                columna_contraste.caption(
                    "Dibuja con el ratón. Trazo blanco sobre fondo negro, como MNIST."
                )
            cajas = segmentacion.digitos(vista)
            parches = [imagenes.parche_de_caja(vista, caja) for caja in cajas]
        elif origen == "Muestra de MNIST":
            indice = columna_entrada.slider(
                "Muestra de prueba", 1, len(x_test), 1, key="dig_indice"
            )
            vista = x_test[indice - 1]
            real = int(y_test[indice - 1])
            columna_contraste.metric("Valor real", real)
            parches = [vista]
            cajas = [imagenes.caja_de_tinta(vista) or (0, 0, 28, 28)]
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
                vista = x_test[0]
                real = int(y_test[0])
                st.info(
                    "Sube una imagen con un dígito. Mientras tanto se muestra "
                    "la primera muestra de MNIST."
                )
            else:
                try:
                    vista = imagenes.preparar_28x28(
                        Image.open(io.BytesIO(archivo.getvalue())), invertir
                    )
                except Exception as error:  # noqa: BLE001 - un archivo raro no es un fallo
                    st.error(f"No se pudo leer la imagen: {error}")
                    st.stop()
            parches = [vista]
            cajas = [imagenes.caja_de_tinta(vista) or (0, 0, 28, 28)]
            columna_contraste.metric("Valor real", real if real is not None else "—")

        st.caption(
            "Lo que recibe la red: 28×28 por dígito, trazo claro (valor alto) "
            "sobre fondo negro (valor bajo), la misma convención de MNIST. "
            f"Bloques de tinta detectados: {len(parches)}."
        )

    familia = catalogo.de_familia("digitos")
    if not parches:
        st.warning("No se detectó ningún dígito en la entrada.")
        return

    columnas = st.columns(len(familia), gap="large")
    resultados = []

    for columna, base in zip(columnas, familia):
        ficha = catalogo.red(base.clave)
        with columna, st.container(border=True):
            if not cabecera(ficha):
                st.info("Red desactivada.")
                continue

            red = modelo(ficha.clave)
            probabilidades = [
                np.asarray(
                    red(entrada_digito_para(ficha.clave, parche), training=False)
                )[0]
                for parche in parches
            ]
            lecturas = [int(fila.argmax()) for fila in probabilidades]
            confianzas = [
                float(fila[digito]) for fila, digito in zip(probabilidades, lecturas)
            ]
            lectura = " ".join(str(digito) for digito in lecturas)

            indicadores = st.columns(3)
            indicadores[0].metric("Números leídos", lectura)
            indicadores[1].metric("Confianza media", f"{np.mean(confianzas):.1%}")
            indicadores[2].metric(
                "Exactitud",
                ficha.valor_texto,
                help="La de la ficha: medida sobre las 10 000 imágenes de prueba.",
            )

            entrada, salida = st.columns([0.42, 0.58])
            with entrada:
                if len(parches) == 1 and vista.shape[0] == 28:
                    dibujar(graficas.entrada_digito(parches[0], "Entrada · 28×28"))
                else:
                    dibujar(
                        graficas.lienzo_segmentado(
                            vista, cajas, [str(digito) for digito in lecturas]
                        )
                    )
            with salida:
                dibujar(
                    graficas.probabilidades(
                        probabilidades[:6],
                        [
                            f"Dígito {indice + 1} (caja {indice + 1})"
                            for indice in range(min(6, len(probabilidades)))
                        ],
                    )
                )
                if len(probabilidades) > 6:
                    st.caption("Se dibujan las barras de los seis primeros dígitos.")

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
                        dibujar(graficas.mapas(red, parches[0], "convolucion_1", 8))
                    with mapas_2:
                        dibujar(graficas.mapas(red, parches[0], "convolucion_2", 8))

            if real is None:
                acierta = "—"
            else:
                acierta = "sí" if lecturas == [real] else "no"
            resultados.append(
                {
                    "Red": ficha.nombre,
                    "Números leídos": lectura,
                    "Confianza media": round(float(np.mean(confianzas)), 4),
                    "Exactitud en prueba": (
                        round(ficha.valor, 4) if ficha.valor is not None else None
                    ),
                    "¿Acierta?": acierta,
                }
            )

    if len(resultados) > 1:
        st.subheader("Comparación")
        st.dataframe(pd.DataFrame(resultados), hide_index=True, width="stretch")
        lecturas_por_red = {fila["Números leídos"] for fila in resultados}
        if len(lecturas_por_red) == 1:
            st.success(f"Las redes activas coinciden: **{lecturas_por_red.pop()}**.")
        else:
            st.warning("Las redes activas no coinciden en la lectura.")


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


# -------------------------------------------------------------------- series


def pestana_series() -> None:
    with st.container(border=True):
        columna_senal, columna_ventana = st.columns([0.32, 0.68])
        nombre = columna_senal.radio(
            "Señal compartida",
            list(datos.SENALES),
            horizontal=True,
            key="ser_senal",
            help="Las cuatro redes reciben la misma ventana de esta señal.",
        )
        senal = datos.SENALES[nombre]
        entradas, objetivos, media, desviacion = ventanas_de_prueba(senal)

        if len(entradas) == 0:
            columna_ventana.warning(
                "La señal es demasiado corta para la ventana con la que se entrenó."
            )
            return

        indice = columna_ventana.slider(
            "Ventana del tramo de prueba",
            0,
            len(entradas) - 1,
            len(entradas) - 1,
            key="ser_ventana",
            help="La última ventana es la más reciente del tramo de prueba.",
        )

    ventana = entradas[indice]
    real = datos.desnormalizar(objetivos[indice], media, desviacion)
    st.caption(
        f"Señal **{nombre}** · entrada de {len(ventana)} muestras · "
        f"horizonte de {len(real)} · ventana {indice + 1} de {len(entradas)}"
    )

    familia = catalogo.de_familia("series")
    columnas = st.columns(len(familia), gap="large")
    resultados = []
    predicciones: dict[str, np.ndarray] = {}

    for columna, base in zip(columnas, familia):
        ficha = catalogo.red(base.clave)
        with columna, st.container(border=True):
            if not cabecera(ficha, mostrar_metrica=False):
                st.info("Red desactivada.")
                continue

            red = modelo_serie(ficha.clave, senal)
            if len(red.input_shape) == 3:
                entrada = ventana.reshape(1, -1, 1)
            else:
                entrada = ventana.reshape(1, -1)

            pronostico = datos.desnormalizar(
                np.asarray(red(entrada, training=False))[0], media, desviacion
            )
            error = float(np.mean((pronostico - real) ** 2))
            en_prueba = ficha.ficha.get("valores", {}).get(senal)
            en_prueba_real = (
                float(en_prueba) * desviacion**2 if en_prueba is not None else None
            )

            indicadores = st.columns(2)
            indicadores[0].metric("MSE en esta ventana", f"{error:.4f}")
            indicadores[1].metric(
                "MSE en prueba",
                f"{en_prueba_real:.4f}" if en_prueba_real is not None else "—",
            )

            dibujar(
                graficas.serie_entrada(
                    np.arange(len(ventana)),
                    ventana,
                    f"{ficha.nombre} · entrada",
                )
            )
            dibujar(
                graficas.serie_salida(
                    np.arange(len(real)),
                    real,
                    {ficha.nombre: pronostico},
                    f"{ficha.nombre} · pronóstico",
                )
            )

            predicciones[ficha.nombre] = pronostico
            resultados.append(
                {
                    "Red": ficha.nombre,
                    "MSE en esta ventana": round(error, 4),
                    "MSE en prueba": (
                        round(en_prueba_real, 4) if en_prueba_real is not None else None
                    ),
                }
            )

    if len(resultados) > 1:
        st.subheader("Comparación")
        dibujar(
            graficas.serie_salida(
                np.arange(len(real)),
                real,
                predicciones,
                "Pronóstico de las redes activas sobre el mismo horizonte",
            )
        )
        st.dataframe(pd.DataFrame(resultados), hide_index=True, width="stretch")
        st.caption(
            "Los dos errores están en la escala de la señal, no en la normalizada."
        )


# -------------------------------------------------------------------- página

st.title("Comparador de redes neuronales")
st.write(
    "Ocho redes de los cuadernos, agrupadas en tres familias. Dentro de cada "
    "familia todas reciben **la misma entrada**, así que la comparación de "
    "salidas es justa. Cada panel se puede apagar por separado."
)

with st.sidebar:
    st.header("Cómo se usa")
    st.markdown(
        "- Elige la **entrada compartida** arriba de cada pestaña.\n"
        "- En dígitos puedes **dibujar** uno o varios números: cada red lee cada "
        "bloque de tinta por separado.\n"
        "- Cada panel muestra **entrada** y **salida** de su red.\n"
        "- El interruptor **Activa** saca la red del lienzo y de la tabla.\n"
        "- La convolucional guarda sus **filtros y mapas** en el desplegable.\n"
        "- En series eliges la **señal** (seno, coseno o la aleatoria) y la "
        "ventana de prueba; las cuatro redes pronostican el mismo horizonte."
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
