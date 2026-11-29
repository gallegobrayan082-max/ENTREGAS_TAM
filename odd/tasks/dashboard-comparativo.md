# Dashboard comparativo de redes neuronales

Rama `feat/dashboard-comparativo`. Entrega autocontenida en `dashboard/`.
Entrenador: `.venv/bin/python -m nucleo.entrenar` (desde `dashboard/`).

## Specs

- **S1** — "crea una carpeta llamada dashboard dentro de entregables". La
  entrega vive en `ENTREGAS/dashboard/` y no importa nada de `ACTIVIDAD 1/`.
- **S2** — "el modelo debe de tener donde cambiar de red neuronal (tomada de
  los notebook como la red densa la red convolucional, series de tiempo, etc)".
  Ocho redes en tres familias: densa y convolucional (dígitos), regresión
  lineal y coseno, y DNN/RNN/LSTM/GRU para series de tiempo.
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

## Restricciones de la entrega

- Artefactos entrenados y versionados en `dashboard/artefactos/` (son < 1 MB
  en total): la app no entrena al abrirse.
- La ventana de series del cuaderno es 1000/200; para que el dashboard
  responda en CPU se usa 250/50 por defecto, con `--completo` para la del
  cuaderno. Se documenta en la ficha de cada red.
- Sin dependencias nuevas: TensorFlow, Streamlit, NumPy, Pandas y Matplotlib,
  las que ya trae el proyecto.

## Tasks

| ID | Qué | Specs | Ruta | Estado |
| --- | --- | --- | --- | --- |
| T1 | Núcleo: rutas, arquitecturas, datos y catálogo | S2,S3 | inline | hecho |
| T2 | Entrenador CLI que produce los 8 artefactos y el catálogo | S2,S3 | inline | hecho |
| T3 | Gráficas de entrada/salida, filtros y mapas | S4,S7 | inline | hecho |
| T4 | App Streamlit: familias, paneles, on/off, tablas | S5,S6 | inline | hecho |
| T5 | Pruebas de núcleo y de la app (AppTest) | S1-S7 | inline | hecho |
| T6 | README con el arranque y la correspondencia con los cuadernos | S1 | inline | hecho |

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

**L4** — Medición de costo en CPU: con ventana 1000 una época de LSTM son
~1,6 min; con 250 son ~6 s. Se adopta 250/50 (paso 100) como perfil por
defecto y se deja `--completo` para reproducir 1000/200.

**L5** — Verificación: 27 pruebas en verde y la app renderiza sin excepciones
bajo `AppTest`. Precisión medida en prueba: densa 97,3 %, convolucional 98,7 %.
Series (MSE autorregresivo, 10 pasos): GRU y LSTM por delante de RNN y DNN.
