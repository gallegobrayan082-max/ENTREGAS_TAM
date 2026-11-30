# Dashboard comparativo de redes neuronales

Ocho redes de los cuadernos de `../ACTIVIDAD 1/`, en una sola página de
Streamlit con tres pestañas. Dentro de cada familia **todas las redes reciben la
misma entrada**, así que comparar sus salidas es justo, y cada panel se puede
apagar para sacarlo del lienzo y de la tabla.

## Arranque

```bash
# 1. Dependencias (si ya existe ../ACTIVIDAD 1/.venv, se puede reutilizar)
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Abrir el dashboard
.venv/bin/python -m streamlit run app.py
```

Queda en <http://127.0.0.1:8501>. Los ocho modelos ya vienen entrenados en
`artefactos/`, así que este repositorio es autocontenido: no hace falta
reentrenar para usarlo. La app **no entrena**: solo lee esos archivos. Si falta
uno, lo dice en pantalla con el comando exacto para generarlo.

Reentrenar todo, solo si quieres reproducir las métricas (unas 12 redes, unos
25 minutos en CPU):

```bash
.venv/bin/python -m nucleo.entrenar
```

Volver a entrenar solo una red:

```bash
.venv/bin/python -m nucleo.entrenar --solo convolucional
.venv/bin/python -m nucleo.entrenar --solo serie_lstm
```

## Las ocho redes

| Familia | Redes | Entrada compartida | Salida |
| --- | --- | --- | --- |
| Dígitos | densa, convolucional | la misma imagen de 28×28, blanco sobre negro | 10 probabilidades, una por dígito |
| Regresión | lineal, coseno | el mismo punto relativo, llevado al dominio de cada una | el valor de la función |
| Series de tiempo | DNN, RNN, LSTM, GRU | la misma ventana de la misma señal | las siguientes muestras de la señal |

Cada familia tiene su pestaña. Las de series no se comparan con las de dígitos
ni con las de regresión: miden cosas distintas y mezclarlas en una tabla sería
comparar peras con manzanas.

Dentro de una familia los paneles van en dos columnas, cada uno con su
interruptor **Activa**, su gráfica de entrada, su gráfica de salida y su
métrica. Debajo, la tabla comparativa. Apagar una red la quita de las tres
cosas y deja las demás donde estaban; con una sola red activa no hay tabla,
porque no hay nada que comparar.

La convolucional además guarda en un desplegable los **filtros** de las dos
convoluciones y los **mapas de características** que activa la imagen, que es
lo que pide el cuaderno de perceptrones.

## Escribir números en el lienzo

El origen por defecto es **Dibujo propio**: un lienzo negro donde se escribe con
el ratón en blanco, que es exactamente el formato de MNIST. El trazo nunca se
invierte: la red siempre recibe **blanco sobre negro**.

Si se escribe `34`, la app parte el dibujo en bloques por las columnas y filas
vacías (`nucleo/segmentacion.py`), recorta cada bloque a 28×28 y cada red lee
**un dígito por bloque**. La tabla muestra la lectura de cada número, su
confianza y si coincide con la etiqueta; la figura del lienzo marca cada bloque
detectado con su número.

Dos detalles que se probaron a propósito:

- un punto suelto del ratón no cuenta como dígito: se descarta lo que mide menos
  del 35 % del bloque más alto;
- dos trazos que casi se tocan siguen siendo dos números si queda al menos una
  columna de aire entre ellos.

Limitación conocida: si dos dígitos se solapan —no queda ninguna columna vacía
entre ellos— se leen como uno solo. El cuaderno de varios dígitos resolvía eso
con ventana deslizante y una clase extra de fondo; aquí se dejó fuera porque las
dos redes de dígitos tienen 10 clases.

## Series de tiempo: seno, coseno y ruido

La tercera pestaña compara las cuatro arquitecturas del cuaderno sobre tres
señales, elegidas con un control:

| Señal | De dónde sale | Longitud |
| --- | --- | --- |
| Seno | `sin(2π·2·t)` con `fs = 1000`, `t ∈ [-2, 2)` | 4000 muestras |
| Coseno | `cos(2π·2·t)`, la de la celda 26 del cuaderno | 4000 muestras |
| Aleatoria | `20 + 0.000025·t + 0.6·sin(2πt/2400) + 0.15·sin(2πt/450) + 0.025·ruido`, semilla 42 | 40000 muestras |

Cada señal se parte **cronológicamente** 70/15/15 y se normaliza con la media y
la desviación del tramo de entrenamiento, nunca con las de toda la serie: usar
estadísticas del futuro sería filtrar información que en producción no existe.

La red recibe una **ventana** de `w` muestras y devuelve las `p` siguientes. En
la pestaña eliges la señal y qué ventana del tramo de prueba mirar; las cuatro
redes pronostican el mismo horizonte sobre la misma ventana, y la figura final
superpone el pronóstico de las activas contra la curva real. La tabla compara el
error cuadrático medio de esa ventana con el del tramo de prueba completo.

La aleatoria es la serie sintética "sensor ambiental" del cuaderno: una
tendencia lenta, dos ciclos de distinto periodo y ruido gaussiano.

Error cuadrático medio en el tramo de prueba (sobre la señal normalizada, que
es la escala en la que entrenaron las redes):

| Red | Seno | Coseno | Aleatoria |
| --- | --- | --- | --- |
| DNN | 0,0007 | 0,0006 | 0,0062 |
| RNN | 0,0175 | 0,0717 | 0,0265 |
| LSTM | 0,0027 | 0,0031 | 0,0194 |
| GRU | 0,0438 | 0,0967 | 0,0135 |

El resultado invita a leerlo con cuidado: **la densa gana en las tres señales**.
No es un fallo de las recurrentes. La densa ve los 250 valores de la ventana a
la vez y de ahí estima la fase de la onda; una recurrente comprime esos 250
pasos en un estado de 64 números antes de expandirlo a las 50 salidas, y esa
compresión cuesta precisión. Entre las recurrentes, la LSTM es la que mejor
sigue el seno y el coseno, la RNN la que peor, y en la señal con ruido la GRU es
la que más se acerca a la densa.

Esto también explica por qué el cuaderno usa ventanas de 1000: con más historia
la recurrente tiene más de dónde sacar la fase. Con 250 la densa tiene ventaja.

### Ventana de 250 y no de 1000

El cuaderno usa `w = 1000`, `p = 200`. Medido en CPU, una época de LSTM con 1000
pasos tarda cerca de 1,6 minutos; con 250 tarda unos 6 segundos. El perfil por
defecto usa **250/50** para que entrenar las doce combinaciones tome minutos y
no horas. Para reproducir la configuración del cuaderno:

```bash
.venv/bin/python -m nucleo.entrenar --solo serie_dnn serie_rnn serie_lstm serie_gru --completo
```

Ojo: con `fs = 1000`, seno y coseno tienen 4000 muestras y su tramo de
validación son 600; una ventana de 1000 no cabe ahí. `--completo` es viable con
la señal aleatoria, y con las otras dos el entrenador avisa y se detiene.

## Fondo blanco o fondo negro

La entrada de las redes de dígitos es siempre blanco sobre negro. Para las
otras dos fuentes —muestra de MNIST o imagen propia— `nucleo/imagenes.py`
normaliza el contraste antes de recortar: mira el marco de la imagen, la
mediana global y, si el marco no dice nada, qué clase de Otsu es la minoritaria,
deja el trazo como valor alto y encuadra el recorte en 28×28 igual que MNIST. En
la pestaña de dígitos hay un control **Contraste** para forzarlo a mano si una
foto rara confunde la detección.

## De dónde sale cada red

| Clave | Cuaderno | Arquitectura |
| --- | --- | --- |
| `densa` | `scratchpad_General(2)`, celda 2 | 784 → 64 → 64 → 10 |
| `convolucional` | `Copia_de_Perceptrones (4)`, celda 10 | Conv2D 32 → pool → Conv2D 64 → pool → 10 |
| `lineal` | `scratchpad_General(2)`, celdas 15-18 | una neurona lineal |
| `coseno` | `scratchpad_General(2)`, celdas 20-24 | 1 → 64 → 64 → 64 → 1 |
| `serie_dnn` | `scratchpad_General(2)`, celda 32 | ventana plana → Dense 64 → horizonte |
| `serie_rnn` | `scratchpad_General(2)`, celda 32 | SimpleRNN 32 → horizonte |
| `serie_lstm` | `scratchpad_General(2)`, celda 32 | LSTM 32 → horizonte |
| `serie_gru` | `scratchpad_General(2)`, celda 32 | GRU 32 → horizonte |

Precisión medida en el conjunto de prueba de MNIST: densa 97,09 % y
convolucional 98,76 %. En regresión el error cuadrático medio ronda 0,001 en las
dos, que es el ruido del muestreo, no un límite del modelo.

## Estructura

```
DASHBOARD 1/
├── app.py                 la página: pestañas, paneles, interruptores, tablas
├── nucleo/
│   ├── rutas.py           dónde viven los artefactos
│   ├── redes.py           las cuatro arquitecturas, con capas con nombre
│   ├── datos.py           MNIST, recta, coseno y las tres señales de series
│   ├── imagenes.py        foto o lienzo → parche de 28×28, blanco sobre negro
│   ├── segmentacion.py    dibujo con varios números → un bloque por dígito
│   ├── catalogo.py        qué red existe, qué recibe, qué devuelve
│   ├── graficas.py        entrada y salida, filtros, mapas y pronósticos
│   └── entrenar.py        entrena las ocho redes y escribe el catálogo
├── artefactos/            los .keras entrenados y catalogo.json
└── pruebas/               núcleo, artefactos y la app con AppTest
```

## Dependencias

Las del proyecto —TensorFlow, Streamlit, NumPy, Pandas y Matplotlib— más
`streamlit-drawable-canvas==0.9.3` para el lienzo. La versión está fijada: la
0.13 falla al importar con Streamlit 1.67 porque usa la API de componentes v2,
mientras que la 0.9.3 usa el protocolo v1, que es el que la página sirve.

## Pruebas

```bash
.venv/bin/python -m pytest pruebas -q
```

Las pruebas de artefactos y de la app se saltan solas si todavía no hay modelos
entrenados, para no atar el código a horas de cómputo. Las de series se saltan
combinación por combinación: puedes tener la densa entrenada y la LSTM no.
