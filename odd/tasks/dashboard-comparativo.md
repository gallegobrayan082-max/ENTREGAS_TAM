# Dashboard comparativo de redes neuronales

Rama `feat/dashboard-comparativo`. Entrega autocontenida en `dashboard/`.
Entrenador: `.venv/bin/python -m nucleo.entrenar` (desde `dashboard/`).

## Specs

- **S1** — "crea una carpeta llamada dashboard dentro de entregables". La
  entrega vive en `ENTREGAS/dashboard/` y no importa nada de `ACTIVIDAD 1/`.
- **S2** — "el modelo debe de tener donde cambiar de red neuronal (tomada de
  los notebook como la red densa la red convolucional, series de tiempo, etc)".
  Cuatro redes en dos familias: densa y convolucional (dígitos), regresión
  lineal y coseno. La familia de series se retiró por indicación del usuario
  (L6, L7).
- **S3** — "cada red tendra su entrada y salida respectivamente". Cada red
  declara en su ficha qué recibe y qué devuelve, y la interfaz lo muestra.
- **S4** — "grafica entrada y salida de cada red". Todo panel dibuja la entrada
  y la salida de esa red. Nada se entrega como texto pelado.
- **S5** — "vamos a dividir la pantalla entre las redes para comparar
  resultados". Las redes de una misma familia comparten la entrada y se
  dibujan en paralelo, en dos columnas, más una tabla comparativa.
- **S6** — "con la opcion de desactivarlas manualmente (on/off)". Cada panel
  tiene su interruptor y apagarlo lo saca del lienzo y de la comparación.
- **S7** — del cuaderno de perceptrones: pestaña densa vs convolucional con
  comparación de rendimiento, reconocer el dígito con fondo blanco o negro,
  y mostrar los filtros (32 y 64) y los mapas de características de las dos
  convoluciones en la interfaz.
- **S8** — indicación del usuario (L6): un **lienzo de dibujo** en la página,
  y la red de dígitos recibe siempre **blanco sobre negro**. Criterio de
  aceptación: el origen por defecto es `Dibujo propio`; el lienzo es negro y
  el trazo blanco; `imagenes.de_lienzo` entrega grises en `[0,1]` con el trazo
  alto, sin invertir; la muestra de MNIST y la imagen propia pasan por el
  mismo contrato.
- **S9** — indicación del usuario (L6): si se escribe **`34`**, cada red debe
  leer un `3` y un `4`, no un solo dígito. Criterio de aceptación: el dibujo se
  parte en bloques por columnas y filas vacías, ordenados de izquierda a
  derecha; cada bloque se recorta a 28×28 y se clasifica por separado; la tabla
  muestra la lectura y la confianza de cada número; lo que mide menos del 35 %
  del bloque más alto se descarta como mota. Limitación documentada: dígitos
  solapados sin columna de aire entre ellos se leen como uno.

## Restricciones de la entrega

- Artefactos entrenados y versionados en `dashboard/artefactos/`: la app no
  entrena al abrirse.
- Sin dependencias nuevas fuera de `streamlit-drawable-canvas==0.9.3`, fijada
  porque la 0.13 falla al importar con Streamlit 1.67 (API de componentes v2).
- La entrada de las redes de dígitos es siempre blanco sobre negro (S8); el
  detector de dominio de `imagenes.py` solo normaliza el contraste de la fuente.

## Tasks

| ID | Qué | Specs | Ruta | Estado |
| --- | --- | --- | --- | --- |
| T1 | Núcleo: rutas, arquitecturas, datos y catálogo | S2,S3 | inline | hecho |
| T2 | Entrenador CLI que produce los artefactos y el catálogo | S2,S3 | inline | hecho |
| T3 | Gráficas de entrada/salida, filtros y mapas | S4,S7 | inline | hecho |
| T4 | App Streamlit: familias, paneles, on/off, tablas | S5,S6 | inline | hecho |
| T5 | Pruebas de núcleo y de la app (AppTest) | S1-S7 | inline | hecho |
| T6 | README con el arranque y la correspondencia con los cuadernos | S1 | inline | hecho |
| T7 | Lienzo blanco sobre negro y contrato de `imagenes.py` | S8 | inline | hecho |
| T8 | Segmentación multi-dígito, paneles por bloque y tabla por número | S9 | inline | hecho |
| T9 | Retirar la familia de series y sus artefactos | S2 | inline | hecho |

## Log

**L1** — Pedido original, verbatim:

> vamos a reorganizar todo, en base a los notebook que hay en la carpeta vamos a
> crear un modelo en python listo para pasarlo a streamlit y crear el dashboards
> (crea una carpeta llamada dashboard dentro de entregables) el modelo debe de
> tener donde cambiar de red neuronal (tomada de los notebook como la red densa
> la red convolucional, series de tiempo, etc) cada red tendra su entrada y
> salida respectivamente grafica entrada y salida de cada red vamos a dividir la
> pantalla entre las redes para comparar resultados con la opcion de
> desactivarlas manualmente (on/off)

**L2** — El enunciado real está en los markdown de
`ACTIVIDAD 1/Copia_de_Perceptrones (4).ipynb` (celdas 6, 14, 18, 23): pestaña
densa y convolucional en el localhost con comparación de rendimiento, dominios
de fondo blanco y negro, y filtros y mapas de características en la página.
Se incorpora como S7.

**L3** — Los cuadernos no guardan modelos. `ACTIVIDAD 1/modelos/` tiene un MLP
de 11 clases (con `fondo`) acoplado al detector de varios dígitos; la entrega
nueva es independiente y de 10 clases, así que se reentrena todo desde
`nucleo.entrenar` con las arquitecturas de los cuadernos.

**L4** — (histórico, superado por L7) Medición de costo en CPU: con ventana 1000
una época de LSTM son ~1,6 min; con 250 son ~6 s. Se adoptó 250/50 y `--completo`
para reproducir 1000/200.

**L5** — Verificación de la primera entrega: 33 pruebas en verde y la app
renderiza sin excepciones bajo `AppTest`. Precisión medida en prueba de MNIST:
densa 97,09 % y convolucional 98,76 %; error cuadrático medio 0,00106 (lineal) y
0,00108 (coseno). Las cuatro redes de series, medidas con MSE sobre el tramo de
prueba: DNN 0,00484, RNN 0,00928, LSTM 0,00949 y GRU 0,00873. (Las cifras de
series quedan como registro; esa familia ya no se entrega.)

**L6** — Indicación del usuario en esta sesión. No es cita literal, es resumen
fiel de lo pedido, en su orden: (1) el número que recibe la red tiene que ser
siempre blanco sobre fondo negro; (2) agregar un lienzo de dibujo en el
dashboard; (3) si se escribe un número de dos cifras como `34`, debe leerse como
`3` y `4`, no como un solo dígito; (4) quedarse solo con la densa, la
convolucional y las de regresión — la familia de series se elimina.

**L7** — Alcance reducido a cuatro redes (S2). Se borran `serie_*` de
`redes.py`, `datos.py`, `catalogo.py`, `graficas.py` y `entrenar.py`, junto con
`--completo` y `config_series`; se borran los cuatro `.keras` de series y sus
entradas de `artefactos/catalogo.json`. Motivo: el usuario pidió solo densa,
convolucional y regresión. `catalogo.completo()` ya solo mira las cuatro fichas
vigentes, así que un catálogo viejo no rompía nada, pero se limpió para que la
carpeta no mienta.

**L8** — Segmentación (S9). Se leyó `ACTIVIDAD 1/actividad1_deteccion_multidigito.ipynb`
(está en `git HEAD`, borrado en el árbol de trabajo): parte la tinta en bloques
por columnas y filas vacías, usa ventana deslizante, una clase 11 (`fondo`) y
supresión de no máximos. Se tomó **solo la partición en bloques**: la ventana
deslizante y la clase `fondo` existen porque ese cuaderno tenía 11 clases, y las
redes de aquí tienen 10. La consecuencia —dígitos solapados se leen como uno— se
documenta en el README y en el docstring de `nucleo/segmentacion.py`.

**L9** — Dos invariantes que se fijaron con prueba y que costaron un error:
`segmentacion.digitos` usaba el umbral de Otsu mientras `imagenes.caja_de_tinta`
usa 0,5, así que la caja de un solo dígito no coincidía entre las dos rutas y la
lectura cambiaba según por dónde pasara la imagen. Se unificó en 0,5 —el lienzo
es blanco puro sobre negro puro— y hay una prueba que exige que ambas cajas sean
idénticas. La segunda: `AppTest` no captura `st.pyplot`, así que las pruebas de
la app cuentan métricas, interruptores y tablas, y las figuras se prueban en
`test_artefactos.py`.

**L10** — Verificación final: 35 pruebas en verde (`pytest pruebas -q`, 121 s),
servidor real en `--server.headless` respondiendo 200 en `/` y en
`/_stcore/health`, y el bundle del componente declarando el protocolo v1
(`streamlit:componentReady`, `streamlit:setComponentValue`), que es el que
Streamlit 1.67 sirve.
