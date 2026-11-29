# Dashboard comparativo de redes neuronales

Cuatro redes de los cuadernos de `../ACTIVIDAD 1/`, en una sola página de
Streamlit. Dentro de cada familia **todas las redes reciben la misma entrada**,
así que comparar sus salidas es justo, y cada panel se puede apagar para sacarlo
del lienzo y de la tabla.

## Arranque

```bash
# 1. Dependencias (si ya existe ../ACTIVIDAD 1/.venv, se puede reutilizar)
python3.13 -m venv .venv
.venv/bin/pip install -r requirements.txt

# 2. Entrenar las cuatro redes y escribir los artefactos
.venv/bin/python -m nucleo.entrenar

# 3. Abrir el dashboard
.venv/bin/python -m streamlit run app.py
```

Queda en <http://127.0.0.1:8501>. La app **no entrena**: lee `artefactos/`. Si
falta un modelo lo dice en pantalla, con el comando exacto para entrenarlo.

Volver a entrenar solo una red:

```bash
.venv/bin/python -m nucleo.entrenar --solo convolucional
```

## Las cuatro redes

| Familia | Redes | Entrada compartida | Salida |
| --- | --- | --- | --- |
| Dígitos | densa, convolucional | la misma imagen de 28×28, blanco sobre negro | 10 probabilidades, una por dígito |
| Regresión | lineal, coseno | el mismo punto relativo, llevado al dominio de cada una | el valor de la función |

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

Precisión medida en el conjunto de prueba de MNIST: densa 97,09 % y
convolucional 98,76 %. En regresión el error cuadrático medio ronda 0,001 en las
dos, que es el ruido del muestreo, no un límite del modelo.

## Estructura

```
dashboard/
├── app.py                 la página: pestañas, paneles, interruptores, tablas
├── nucleo/
│   ├── rutas.py           dónde viven los artefactos
│   ├── redes.py           las cuatro arquitecturas, con capas con nombre
│   ├── datos.py           MNIST, recta y coseno
│   ├── imagenes.py        foto o lienzo → parche de 28×28, blanco sobre negro
│   ├── segmentacion.py    dibujo con varios números → un bloque por dígito
│   ├── catalogo.py        qué red existe, qué recibe, qué devuelve
│   ├── graficas.py        entrada y salida, filtros y mapas de características
│   └── entrenar.py        entrena las cuatro redes y escribe el catálogo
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
entrenados, para no atar el código a horas de cómputo.
