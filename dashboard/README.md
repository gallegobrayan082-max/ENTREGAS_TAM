# Dashboard comparativo de redes neuronales

Ocho redes de los cuadernos de `../ACTIVIDAD 1/`, en una sola página de
Streamlit. Dentro de cada familia **todas las redes reciben la misma entrada**,
así que comparar sus salidas es justo, y cada panel se puede apagar para sacarlo
del lienzo y de la tabla.

## Arranque

```bash
# 1. Dependencias (si ya existe ../ACTIVIDAD 1/.venv, se puede reutilizar)
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Entrenar las ocho redes y escribir los artefactos
.venv/bin/python -m nucleo.entrenar

# 3. Abrir el dashboard
.venv/bin/python -m streamlit run app.py
```

Queda en <http://127.0.0.1:8501>. La app **no entrena**: lee `artefactos/`. Si
falta un modelo lo dice en pantalla, con el comando exacto para entrenarlo.

Volver a entrenar solo una red:

```bash
.venv/bin/python -m nucleo.entrenar --solo convolucional
.venv/bin/python -m nucleo.entrenar --solo serie_lstm serie_gru
```

## Las ocho redes

| Familia | Redes | Entrada compartida | Salida |
| --- | --- | --- | --- |
| Dígitos | densa, convolucional | la misma imagen de 28×28 | 10 probabilidades, una por dígito |
| Regresión | lineal, coseno | el mismo punto relativo, llevado al dominio de cada una | el valor de la función |
| Series de tiempo | DNN, RNN, LSTM, GRU | la misma ventana del tramo de prueba | las siguientes muestras del sensor |

Dentro de una familia los paneles van en dos columnas, cada uno con su
interruptor **Activa**, su gráfica de entrada, su gráfica de salida y su
métrica. Debajo, la tabla comparativa. Apagar una red la quita de las tres
cosas y deja las demás donde estaban.

La convolucional además guarda en un desplegable los **filtros** de las dos
convoluciones y los **mapas de características** que activa la imagen, que es
lo que pide el cuaderno de perceptrones.

## De dónde sale cada red

| Clave | Cuaderno | Arquitectura |
| --- | --- | --- |
| `densa` | `scratchpad_General(2)`, celda 2 | 784 → 64 → 64 → 10 |
| `convolucional` | `Copia_de_Perceptrones (4)`, celda 10 | Conv2D 32 → pool → Conv2D 64 → pool → 10 |
| `lineal` | `scratchpad_General(2)`, celdas 15-18 | una neurona lineal |
| `coseno` | `scratchpad_General(2)`, celdas 20-24 | 1 → 64 → 64 → 64 → 1 |
| `serie_dnn` | `scratchpad_General(2)`, celda 32 | ventana → 64 → horizonte |
| `serie_rnn` | `scratchpad_General(2)`, celda 32 | SimpleRNN 32 → horizonte |
| `serie_lstm` | `scratchpad_General(2)`, celda 32 | LSTM 32 → horizonte |
| `serie_gru` | `scratchpad_General(2)`, celda 32 | GRU 32 → horizonte |

## Fondo blanco o fondo negro

El cuaderno de perceptrones pide que el dígito se reconozca con los dos
dominios. `nucleo/imagenes.py` decide cuál es el fondo con tres señales (el
marco de la imagen, la mediana global y, si el marco no dice nada, qué clase de
Otsu es la minoritaria), deja el trazo como valor alto y encuadra el recorte en
28×28 igual que MNIST. En la pestaña de dígitos hay un control **Contraste**
para forzarlo a mano si una foto rara confunde la detección.

## Ventana de series: por qué 250 y no 1000

El cuaderno usa ventana 1000 y horizonte 200. Medido en CPU, una época de LSTM
con 1000 pasos tarda ~1,6 min; con 250 tarda ~6 s. El perfil por defecto usa
**250/50** para que entrenar las cuatro redes de series tome minutos y no horas.
Para reproducir la configuración del cuaderno:

```bash
.venv/bin/python -m nucleo.entrenar --completo
```

La app lee la ventana y el horizonte de `artefactos/catalogo.json`, así que
cambia sola: no hay números duplicados en la interfaz.

## Estructura

```
dashboard/
├── app.py                 la página: pestañas, paneles, interruptores, tablas
├── nucleo/
│   ├── rutas.py           dónde viven los artefactos
│   ├── redes.py           las ocho arquitecturas, con capas con nombre
│   ├── datos.py           MNIST, recta, coseno, serie sintética y ventanas
│   ├── imagenes.py        foto → parche de 28×28 (los dos dominios)
│   ├── catalogo.py        qué red existe, qué recibe, qué devuelve
│   ├── graficas.py        entrada y salida, filtros y mapas de características
│   └── entrenar.py        entrena las ocho redes y escribe el catálogo
├── artefactos/            los .keras entrenados y catalogo.json
└── pruebas/               núcleo, artefactos y la app con AppTest
```

## Pruebas

```bash
.venv/bin/python -m pytest pruebas -q
```

Las pruebas de artefactos y de la app se saltan solas si todavía no hay modelos
entrenados, para no atar el código a horas de cómputo.
