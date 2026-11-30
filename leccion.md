# Lección: agrupar viviendas de California por región e ingresos con K-Means

> Esta lección está escrita para alguien que **nunca ha hecho Machine Learning**.
> Cada paso explica **qué** hacemos y, sobre todo, **por qué** lo hacemos.

---

## 0. La idea general en dos frases

Tenemos miles de zonas de California, cada una con su **ubicación** (latitud y longitud) y el
**ingreso medio** de quienes viven allí. Queremos que el ordenador las **agrupe solo**, sin que
le digamos cómo, en 6 grupos de zonas "parecidas"; después usaremos esos grupos para enseñar a
otro modelo a **predecir** a qué grupo pertenece una zona nueva.

### Dos tipos de aprendizaje que vamos a usar

| Tipo | Qué significa | En este proyecto |
|---|---|---|
| **No supervisado** | Le damos datos **sin respuesta correcta** y el algoritmo busca patrones por su cuenta. | **K-Means** descubre 6 grupos (Parte 1). |
| **Supervisado** | Le damos datos **con la respuesta correcta** (una "etiqueta") y aprende a predecirla. | Un clasificador aprende a predecir el grupo (Parte 2). |

Es decir: primero un modelo **inventa** las etiquetas y luego otro modelo **aprende** a ponerlas.

### Estructura de carpetas

```
datos/housing.csv                  ← datos originales descargados
01_categorizacion/                 ← Parte 1: K-Means y creación de la columna "cluster"
    categorizacion.py              ← el código, comentado paso a paso
    train_con_cluster.csv          ← datos de entrenamiento + columna cluster
    test_con_cluster.csv           ← datos de prueba + columna cluster
    resumen_clusters.csv           ← tabla que describe cada grupo
    kmeans.joblib                  ← el modelo K-Means guardado
    grafico_mapa_clusters.png      ← mapa de los grupos
    grafico_vistas_train_test.png  ← 6 vistas: train y test, tres ángulos
02_modelo/                         ← Parte 2: el modelo supervisado (pendiente de decidir)
leccion.md                         ← este documento
```

Para reproducir la Parte 1: `python 01_categorizacion/categorizacion.py` desde la raíz del proyecto
(requiere `pandas`, `scikit-learn`, `matplotlib` y `joblib`).

---

# PARTE 1 · Categorización con K-Means

## Paso 1. Conseguir los datos

Descargamos `housing.csv` (el conjunto *California Housing*, censo de 1990) y lo guardamos en
`datos/`. Tiene **20 640 filas**, y cada fila **no es una casa sino un "bloque censal"**: un barrio
pequeño de unos cientos de personas. Tiene 9 columnas, pero solo nos interesan tres:

| Columna | Qué es | Unidades |
|---|---|---|
| `Latitude` | Latitud: cuánto al **norte** está la zona | grados (32,5 → 42) |
| `Longitude` | Longitud: cuánto al **oeste/este** (más negativo = más al oeste, hacia el mar) | grados (−124 → −114) |
| `MedInc` | Ingreso **mediano** de los hogares del bloque | **decenas de miles de $** (3,5 = 35 000 $/año) |

**¿Por qué quitamos el resto de columnas?** Porque la pregunta es "¿cómo se agrupan las zonas según
*dónde están* y *cuánto ganan*?". Si metiéramos también, por ejemplo, la edad de las casas, los grupos
mezclarían criterios que no nos interesan y serían más difíciles de interpretar.

Usamos **pandas**, la librería estándar de Python para tablas de datos (piensa en un Excel que se
maneja con código).

## Paso 2. Revisar los datos antes de tocar nada

Antes de entrenar cualquier cosa hay que mirar los datos. Comprobamos:

- **Valores nulos (vacíos):** 0 en las tres columnas. No hay que rellenar nada.
- **Filas duplicadas:** 5 de 20 640 (0,02 %). Son bloques distintos que casualmente tienen las mismas
  coordenadas e ingreso. **Decisión: las dejamos**; son datos reales y no afectan al resultado.
- **Escalas de las columnas:**

| | Latitude | Longitude | MedInc |
|---|---|---|---|
| media | 35,63 | −119,57 | 3,87 |
| desviación típica | **2,14** | **2,00** | **1,90** |
| mín – máx | 32,5 – 42,0 | −124,4 – −114,3 | 0,5 – 15,0 |

**¿Por qué nos importa la escala?** K-Means agrupa por **distancia**: dos puntos son "parecidos" si están
cerca. Si una columna se moviera en miles y otra en unidades, la grande dominaría la distancia y la otra
sería ignorada. Por eso a menudo se "estandarizan" las columnas (se ponen todas en la misma escala).

**Decisión: no estandarizamos.** Las tres columnas tienen una dispersión (desviación típica) casi idéntica,
≈ 2, así que **ya pesan lo mismo** de forma natural. Además, mantener las unidades originales hace que los
centros de los grupos se lean directamente (latitud real, ingreso real).

> Curiosidad: el ingreso máximo es exactamente 15,0 en muchas filas. Es un **tope** del censo:
> "15 o más". Lo verás como una línea plana arriba del todo en los gráficos.

## Paso 3. Separar en entrenamiento (train) y prueba (test): 80 / 20

Dividimos los datos **al azar** en dos montones:

- **Train (80 % → 16 512 filas):** con lo que el modelo aprende.
- **Test (20 % → 4 128 filas):** datos que el modelo **no ve** mientras aprende y que guardamos para examinarlo.

**¿Por qué?** Es como estudiar para un examen: si el examen tiene exactamente las mismas preguntas que
practicaste, sacarás un 10 aunque no hayas entendido nada. El test es el "examen con preguntas nuevas"
que nos dice si el modelo **generaliza**, es decir, si funciona con datos que no conocía.

Usamos `train_test_split(..., test_size=0.2, random_state=42)`. El `random_state=42` es una **semilla**:
fija el azar para que, si alguien vuelve a ejecutar el código, obtenga exactamente el mismo reparto.
(El 42 no tiene nada especial; es una convención.)

## Paso 4. Entrenar K-Means con 6 grupos

### Cómo funciona K-Means, explicado sin fórmulas

1. Coloca **6 "centros"** al azar en el espacio (latitud, longitud, ingreso).
2. Cada zona se asigna al **centro más cercano**.
3. Cada centro se mueve al **punto medio** de las zonas que le han tocado.
4. Se repiten los pasos 2 y 3 hasta que los centros dejan de moverse.

El resultado: 6 grupos donde cada zona está lo más cerca posible del centro de su grupo.

### Decisiones tomadas

- `n_clusters=6`: nos lo pide el enunciado.
- `n_init=10`: como el punto de partida es al azar, K-Means se ejecuta **10 veces** con arranques distintos y
  se queda con la mejor solución. Evita quedarnos con un mal resultado por mala suerte.
- `random_state=42`: reproducibilidad, igual que antes.
- **Entrenamos K-Means solo con train.** Al test le aplicamos `predict`, que simplemente lo asigna al centro
  más cercano de los ya aprendidos. **¿Por qué?** Si usáramos el test para aprender los grupos, la información
  del "examen" se colaría en el entrenamiento (en ML se llama *fuga de datos* o *data leakage*) y luego la
  evaluación sería tramposa.

## Paso 5. Crear y categorizar la columna `cluster`

K-Means devuelve, para cada fila, un número del 0 al 5. Lo guardamos en una columna nueva llamada **`cluster`**
tanto en train como en test.

### Decisión 1: renumerar los grupos por ingreso (0 = más bajo … 5 = más alto)

K-Means numera los grupos **sin ningún orden**: el "grupo 3" podría ser cualquiera, y si cambias una coma
del código podría cambiar de número. Por eso **renumeramos según el ingreso medio del centro de cada grupo**:
`0` es el grupo con el centro de ingreso más bajo y `5` el más alto.
Así el número aporta información y el resultado es **estable** y fácil de explicar.

### Decisión 2: tipo de dato categórico (`pandas.Categorical`), con valores 0–5

Aunque son números, **no son cantidades**: el grupo 4 no es "el doble" del grupo 2, y no tiene sentido sumarlos
ni hacer medias. Son **etiquetas**, como "rojo", "verde", "azul". Por eso la columna se guarda con el tipo
`category` de pandas y con las 6 categorías declaradas (0, 1, 2, 3, 4, 5).

**¿Por qué no la marcamos como "ordenada"?** Porque el orden por ingreso solo es aproximado: un grupo no es
"más que otro" en todo (también se diferencian en la región). La numeración ayuda a leer, pero
estadísticamente la tratamos como categorías sin orden.

**¿Por qué números y no nombres como "Norte-rico"?** Los números son lo que esperan los modelos de
clasificación de la Parte 2, y el significado de cada número queda documentado en la tabla de abajo.

### Qué es cada grupo (datos de train)

| cluster | Zonas | % | Latitud media | Longitud media | Ingreso medio | Rango de ingreso | Interpretación |
|---|---|---|---|---|---|---|---|
| **0** | 1 348 | 8,2 % | 36,1 | −119,7 | 2,69 | 0,5 – 5,4 | **Valle Central** (Fresno, Bakersfield…), ingresos bajos |
| **1** | 3 919 | 23,7 % | 38,4 | −121,9 | 2,83 | 0,5 – 4,6 | **Norte** (Sacramento, Bahía, norte rural), ingresos bajos-medios |
| **2** | 5 628 | 34,1 % | 33,8 | −117,8 | 2,89 | 0,5 – 4,4 | **Sur** (Los Ángeles, San Diego, interior), ingresos bajos-medios |
| **3** | 2 251 | 13,6 % | 37,7 | −122,0 | 5,51 | 3,9 – 9,6 | **Norte / Bahía de San Francisco**, ingresos medio-altos |
| **4** | 3 024 | 18,3 % | 33,9 | −118,0 | 5,59 | 4,2 – 8,9 | **Sur / Los Ángeles y costa**, ingresos medio-altos |
| **5** | 342 | 2,1 % | 35,2 | −119,5 | 11,12 | 8,3 – 15,0 | **Ingresos muy altos**, repartidos entre la Bahía y Los Ángeles |

El reparto en test es casi idéntico (8,2 / 23,2 / 36,0 / 12,6 / 17,8 / 2,2 %), lo que confirma que train y
test se parecen y que el corte al azar fue correcto.

## Paso 6. Gráficos de puntos y qué se ve en ellos

### Gráfico 1 · `01_categorizacion/grafico_mapa_clusters.png`

![Mapa de los grupos](01_categorizacion/grafico_mapa_clusters.png)

Cada punto es una zona, colocada según su longitud (eje horizontal) y latitud (eje vertical): **es literalmente
el mapa de California**. El color y la forma indican el grupo. Los símbolos grandes con borde blanco son los
**centros** de cada grupo, con su ingreso medio.

Qué se ve:

1. **California se divide en norte, centro y sur.** Naranja (1) y amarillo (3) ocupan el norte; azul (0) el
   valle central; verde agua (2) y rosa (4) el sur.
2. **Dentro de cada región hay un grupo "pobre" y otro "rico"** que ocupan el **mismo sitio en el mapa**: en el
   norte, 1 y 3 se mezclan; en el sur, 2 y 4 también. Lo que los separa **no es el lugar, sino el ingreso**.
3. **El grupo 5 (verde oscuro, cruces) no es una región.** Sus puntos aparecen en la Bahía de San Francisco **y**
   en Los Ángeles. Su centro cae en mitad del estado, ¡donde casi no hay viviendas! Es la media de dos zonas
   lejanas. Lección importante: **un centro de K-Means no tiene por qué ser un lugar real**.

### Gráfico 2 · `01_categorizacion/grafico_vistas_train_test.png`

![Vistas train y test](01_categorizacion/grafico_vistas_train_test.png)

Arriba train, abajo test; tres ángulos de las mismas tres variables:

- **Ingreso vs latitud / ingreso vs longitud (columnas 2 y 3):** se ve una **línea horizontal muy clara
  en torno a 4** (40 000 $). Por debajo están los grupos 0, 1 y 2; por encima, 3 y 4; y por encima de ~8,5
  el grupo 5. Es decir, K-Means ha cortado primero por **ingreso** y después por **región**.
- Se ven dos "columnas" de puntos muy densas, en latitud ≈ 34 (Los Ángeles) y ≈ 37,8 (Bahía de San Francisco):
  allí vive la mayoría de la población, y es donde aparecen los ingresos más altos.
- **Las filas de train y test se ven iguales.** Los grupos aprendidos con train se aplican al test sin
  sorpresas: el modelo **generaliza**.

### Conclusión de la Parte 1

K-Means ha encontrado una estructura con sentido: **3 regiones geográficas × 2 niveles de ingreso**, más un
grupo aparte de **ingresos muy altos**. Las fronteras entre grupos son, en esencia, **cortes rectos**:
"ingreso por encima o por debajo de X" y "latitud por encima o por debajo de Y". Esto será clave para elegir
el modelo de la Parte 2.

Hay que tener en cuenta también que los grupos están **desequilibrados**: el 2 tiene el 34 % de las zonas y
el 5 solo el 2 %.

---

# PARTE 2 · Elegir y entrenar un modelo supervisado

*(Pendiente: el modelo se discutirá antes de entrenarlo. Esta sección se completará después.)*
