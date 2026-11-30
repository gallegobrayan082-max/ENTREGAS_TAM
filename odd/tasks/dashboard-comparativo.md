# Dashboard comparativo de redes neuronales

Rama `feat/dashboard-comparativo`. Entrega autocontenida en `DASHBOARD 1/`.
Entrenador: `.venv/bin/python -m nucleo.entrenar` (desde `DASHBOARD 1/`).

## Specs

- **S1** — "crea una carpeta llamada dashboard dentro de entregables". La
  entrega vive en `ENTREGAS/DASHBOARD 1/` y no importa nada de `ACTIVIDAD 1/`.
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

- **S10** — indicación del usuario (L11): una **tercera pestaña** `Series de
  tiempo` en el mismo dashboard, independiente de dígitos y regresión, con las
  cuatro redes del cuaderno (`DNN`, `RNN`, `LSTM`, `GRU`) y la misma mecánica
  que las otras familias: entrada compartida, un panel por red con su
  interruptor, gráfica de entrada, gráfica de salida y tabla comparativa.
  Las redes de dígitos y de regresión no participan de esta comparación.
- **S11** — indicación del usuario (L11): el enfoque son **seno, coseno y una
  señal "aleatoria"**. Las tres se seleccionan con un control en la pestaña y
  son las del cuaderno `scratchpad_General(2)`, celdas 26 y 31-32:
  seno y coseno con `f = 2`, `fs = 1000`, `t = np.arange(-2, 2, 1/fs)`; la
  aleatoria es la serie sintética `20 + 0.000025·t + 0.6·sin(2πt/2400) +
  0.15·sin(2πt/450) + 0.025·randn`, con `n = 40000`.
- **S12** — la ventana y el horizonte son los del cuaderno (`w = 1000`,
  `p = 200`, paso 50, `unidades = 64`, split 70/15/15, normalización con media
  y desviación del entrenamiento). Para que entrene en minutos y no en horas en
  CPU se usa `250/50` por defecto, con `--completo` para reproducir `1000/200`.

## Restricciones de la entrega

- Artefactos entrenados y versionados en `DASHBOARD 1/artefactos/`: la app no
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
| T10 | Señales seno, coseno y aleatoria, y ventanas del cuaderno | S11,S12 | delegado | hecho |
| T11 | Cuatro arquitecturas de series y su ficha de catálogo | S10,S12 | delegado | hecho |
| T12 | Gráficas de ventana y de pronóstico | S10 | delegado | hecho |
| T13 | Entrenador de las tres señales por red | S11,S12 | delegado | hecho |
| T14 | Pestaña `Series de tiempo` en la app | S10,S11 | inline | hecho |
| T15 | Pruebas, README y verificación de la pestaña nueva | S10-S12 | inline | hecho |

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

**L11** — Indicación del usuario (resumen fiel, no cita literal): volver a las
series de tiempo partiendo del notebook como estaban antes, pero en **otra
sección** del dashboard; no se comparan las redes de las otras familias con las
series; dos cosas puntuales: lo mismo que ya se hizo (paneles, on/off, tabla)
pero con series de tiempo, y el enfoque en **seno, coseno y una señal
aleatoria**; se llega con una **pestaña adicional** en el mismo dashboard.

**L12** — El notebook fuente no está versionado: vive en
`ACTIVIDAD 1/notebook_clases/scratchpad_General(2).ipynb` (untracked). De ahí
salen las tres señales (S11), la ventana 1000/200 con paso 50 y unidades 64, el
split 70/15/15 y la normalización con estadísticas del entrenamiento. Las cuatro
arquitecturas son las de la celda 32: `Dense(64) → Dense(p)`,
`SimpleRNN(32) → Dense(p)`, `LSTM(32) → Dense(p)` y `GRU(32) → Dense(p)`, todas
con `loss='mse'` y `adam`.

**L13** — Se mantiene el criterio de L4/L7 para el costo: `250/50` por defecto
y `--completo` para la ventana del cuaderno. Con `1000/200` una época de LSTM
tarda ~1,6 min; con `250/50`, ~6 s. Entrenar tres señales por cuatro redes con
la ventana completa serían horas de CPU para una demostración.

**L14** — Primer entrenamiento de series con la configuración heredada (32
unidades, 40 épocas, paciencia 8). Resultado: la densa daba MSE 0,006 en seno y
0,013 en la aleatoria, mientras las recurrentes quedaban entre 0,028 y 0,192. Al
leer el log de épocas se vio el problema real: las recurrentes **llegaban a la
época 40 con la pérdida todavía bajando**, o sea que no habían convergido; no
era un resultado, era un presupuesto de entrenamiento agotado. Medición directa
de un LSTM sobre el seno: 32 unidades y 100 épocas dan 0,0267; 64 unidades y 100
épocas dan 0,0097, frente a 0,162 con la configuración heredada. Se adopta la de
la celda 32 del cuaderno —64 unidades— con 100 épocas y paciencia 12, y se
reentrena. Publicar la primera tabla habría sido comparar una red madura con
tres a medio entrenar.

**L10** — Verificación de la entrega anterior: 35 pruebas en verde (`pytest pruebas -q`, 121 s),
servidor real en `--server.headless` respondiendo 200 en `/` y en
`/_stcore/health`, y el bundle del componente declarando el protocolo v1
(`streamlit:componentReady`, `streamlit:setComponentValue`), que es el que
Streamlit 1.67 sirve.

**L15** — Verificación de la pestaña de series: 61 pruebas en verde
(`pytest pruebas -q`, 260 s), servidor real en headless con 200 en `/` y en
`/_stcore/health` y sin trazas de error. MSE en el tramo de prueba con la
configuración definitiva (64 unidades, hasta 100 épocas, paciencia 12): DNN
0,00068 / 0,00058 / 0,00619; RNN 0,01751 / 0,07173 / 0,02652; LSTM 0,00267 /
0,00310 / 0,01939; GRU 0,04383 / 0,09666 / 0,01347, en el orden seno, coseno y
aleatoria. La densa gana en las tres señales y el README explica por qué: ve la
ventana completa y estima la fase, mientras las recurrentes comprimen 250 pasos
en 64 números. Entrenar las doce combinaciones toma 18 min en CPU con 250/50.
