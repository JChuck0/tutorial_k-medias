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
02_modelo/                         ← Parte 2: modelos supervisados que predicen el cluster
    arbol_decision.py              ← entrena y evalúa el Árbol de decisión
    arbol_decision/                ← modelo guardado, métricas, reglas y gráficos del árbol
    random_forest.py               ← entrena el Random Forest y lo compara con el árbol
    random_forest/                 ← modelo guardado, métricas, comparación y gráficos
leccion.md                         ← este documento
```

Para reproducirlo todo, ejecuta en este orden desde la raíz del proyecto
(requiere `pandas`, `scikit-learn`, `matplotlib` y `joblib`):

```
python 01_categorizacion/categorizacion.py
python 02_modelo/arbol_decision.py
python 02_modelo/random_forest.py
```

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

## Paso 7. ¿Para qué queremos otro modelo si ya tenemos K-Means?

K-Means ya sabe asignar un grupo a una zona nueva, así que la pregunta es razonable. Hay dos motivos:

1. **Es el flujo típico en la vida real:** primero se *descubren* segmentos con un método no supervisado y luego
   se entrena un clasificador que los asigna de forma rápida y, sobre todo, **explicable** ("esta zona es del
   grupo 3 porque gana más de 41 000 $ y está al norte de la latitud 35").
2. **Es un ejercicio perfecto para aprender:** como la respuesta correcta la ha fijado K-Means, sabemos que existe
   una solución exacta. Si el clasificador no se acercara al 100 %, sabríamos que algo va mal.

Ahora el problema es **supervisado**:

- **Entradas (X):** `Latitude`, `Longitude`, `MedInc`.
- **Salida a predecir (y):** `cluster` (6 categorías). Es un problema de **clasificación multiclase**.
- Usamos **exactamente el mismo train y test** de la Parte 1. El test sigue siendo el examen que nadie ha visto.

## Paso 8. Por qué elegimos estos modelos

Antes de entrenar comparamos cuatro opciones. Lo decisivo fue esto: **las fronteras entre grupos de K-Means son
líneas rectas** (cada frontera es la línea que queda a medio camino entre dos centros), así que casi cualquier
clasificador acertaría más del 95 %. El criterio, entonces, fue **qué se puede entender y enseñar mejor**.

| Modelo | A favor | En contra | Decisión |
|---|---|---|---|
| **Árbol de decisión** | Aprende reglas "si… entonces…" que se pueden leer y dibujar | Imita las fronteras inclinadas con "escalones" y puede memorizar | **Elegido (modelo principal)** |
| **Random Forest** | Muchos árboles votando: más robusto y preciso | Es una "caja negra" difícil de explicar | **Elegido (para comparar)** |
| Regresión logística | Fronteras rectas, como las de K-Means | Menos intuitiva y habría que escalar | Descartado |
| KNN | Usa la misma idea de distancia que K-Means | No aprende reglas: memoriza y es lento al predecir | Descartado |

Entrenamos **primero el árbol** y **después el Random Forest**, para ver qué ganamos (o perdemos) al pasar de un
modelo sencillo y explicable a uno más potente.

## Paso 9. Cómo vamos a medir si un modelo es bueno

- **Accuracy (exactitud):** porcentaje de zonas bien clasificadas. Fácil de entender, pero **engaña con grupos
  desequilibrados**: un modelo que nunca acertase el grupo 5 (solo el 2 % de las zonas) podría tener un 98 %.
- **Precision (precisión) por grupo:** de las zonas que el modelo dice que son del grupo X, ¿cuántas lo son de verdad?
- **Recall (sensibilidad) por grupo:** de las zonas que son del grupo X, ¿cuántas encuentra el modelo?
- **F1:** combina precision y recall en un número (una media que castiga si una de las dos es baja).
- **F1 macro:** la media del F1 de los 6 grupos **dándoles el mismo peso**. Así el grupo 5, aunque sea pequeño,
  cuenta tanto como el grupo 2. **Es la métrica que usamos para elegir hiperparámetros.**
- **Matriz de confusión:** una tabla que muestra, para cada grupo real (filas), qué grupo predijo el modelo
  (columnas). La diagonal son los aciertos; todo lo que está fuera son errores, y dice **con qué se confunde**.

## Paso 10. Árbol de decisión (`02_modelo/arbol_decision.py`)

### Cómo funciona un árbol, sin fórmulas

Es como el juego de las **"20 preguntas"**. El árbol busca la pregunta de sí/no que mejor separa los grupos
(por ejemplo, "¿latitud ≤ 34,9?"), divide los datos en dos y repite el proceso en cada mitad, hasta que cada
"hoja" final queda (casi) con un solo grupo. Para predecir una zona nueva, basta con seguir las preguntas
desde arriba hasta una hoja.

### 10.1 Primer intento: un árbol sin límites

Dejamos crecer el árbol todo lo que quiera:

| | Resultado |
|---|---|
| Profundidad (preguntas seguidas como máximo) | 12 |
| Hojas (reglas finales) | 117 |
| Accuracy en **train** | **100 %** |
| Accuracy en **test** | **99,47 %** |

Un 100 % en train es una **señal de alarma**: el árbol puede haberse aprendido los datos "de memoria"
(*sobreajuste* u *overfitting*), como quien se aprende las respuestas del examen sin entender la materia.
Lo que importa es el test, y ahí obtiene un 99,47 %, así que en este caso el sobreajuste es pequeño. Aun así,
**no debemos elegir el tamaño del árbol mirando el test** (lo estaríamos usando para aprender, y dejaría de ser
un examen limpio). Para eso existe la validación cruzada.

### 10.2 Ajustar los hiperparámetros con validación cruzada

Los **hiperparámetros** son los "ajustes" que decidimos nosotros antes de entrenar (el modelo no los aprende).
En un árbol, los más importantes son:

- `max_depth`: el número máximo de preguntas seguidas. Si es pequeño, el árbol se queda corto; si es grande, puede memorizar.
- `min_samples_leaf`: cuántas zonas, como mínimo, debe tener cada hoja. Si es más alto, el árbol es más prudente.

**Validación cruzada (5 particiones):** partimos **el train** en 5 trozos. Entrenamos con 4 y evaluamos con el
quinto, y lo repetimos 5 veces cambiando el trozo de evaluación. La media de las 5 notas es una estimación fiable
de cómo funcionará el modelo con datos nuevos, **sin tocar el test**. Usamos particiones *estratificadas*: cada
trozo conserva la misma proporción de cada grupo (importante para que el grupo 5, que es pequeño, aparezca en todos).

`GridSearchCV` prueba todas las combinaciones (10 profundidades × 4 valores de hoja mínima = 40 combinaciones,
cada una 5 veces) y se queda con la de mayor F1 macro.

![Curva de profundidad](02_modelo/arbol_decision/curva_profundidad.png)

| Profundidad | F1 train | F1 validación |
|---|---|---|
| 2 | 0,619 | 0,618 |
| 3 | 0,949 | 0,946 |
| 4 | 0,969 | 0,964 |
| 6 | 0,988 | 0,980 |
| 8 | 0,998 | 0,989 |
| 10 | 1,000 | 0,990 |
| **12** | **1,000** | **0,990** |
| sin límite | 1,000 | 0,990 |

Qué nos dice la curva:

- Con **2 preguntas** el árbol solo puede separar 4 grupos, así que no le alcanza para 6: F1 de 0,62.
- Con **3 preguntas** ya llega al 95 %: lo esencial se decide con muy pocas reglas.
- A partir de **10–12** la validación deja de mejorar. El ganador es **`max_depth=12`, `min_samples_leaf=1`**,
  que en la práctica es el mismo árbol que el "sin límites".

**¿Por qué aquí no castiga dejarlo crecer?** En datos reales, un árbol muy profundo suele empeorar en validación
porque memoriza el **ruido** (errores y casualidades de los datos). Pero nuestras etiquetas no tienen ruido: las
ha puesto K-Means con una regla exacta. Por eso afinar más y más solo ayuda a dibujar mejor las fronteras.
**Esto es una particularidad de este ejercicio, no una regla general.**

> Si priorizásemos la **sencillez**, un árbol de profundidad 6 da un 98 % con muchas menos reglas. Es una
> decisión de negocio: ¿vale la pena un 1 % más de aciertos a cambio de un árbol más difícil de leer?

### 10.3 Lo que ha aprendido el árbol

![Primeros niveles del árbol](02_modelo/arbol_decision/arbol_primeros_niveles.png)

Las tres primeras preguntas resumen casi todo lo que descubrimos en la Parte 1:

1. **¿Latitud ≤ 34,9?** → separa el **sur** del **norte/centro**.
2. **¿Ingreso ≤ 4,2?** (en ambos lados) → separa ingresos **bajos** de **altos**. Es la línea horizontal de ~4
   que vimos en los gráficos.
3. En el sur con ingresos bajos: **¿longitud ≤ −119,5?**. En el norte con ingresos bajos: **¿longitud ≤ −120,7?**
   (esto separa el Valle Central, grupo 0, de la costa). Con ingresos altos: **¿ingreso ≤ 8,7 / 9,4?** (esto
   separa a los muy ricos, grupo 5).

Todas las reglas están en texto en `02_modelo/arbol_decision/reglas_arbol.txt`.

### 10.4 Resultado en test

| Métrica | Valor |
|---|---|
| Accuracy test | **99,47 %** (22 errores de 4 128) |
| F1 macro test | **0,9925** |
| Importancia de las variables | Ingreso 0,52 · Latitud 0,33 · Longitud 0,15 |

![Matriz de confusión del árbol](02_modelo/arbol_decision/matriz_confusion.png)

En la matriz de confusión casi todo está en la diagonal. Los pocos errores son **entre grupos vecinos**:
0↔1 (valle central y norte, con ingresos bajos), 1↔3 (norte con ingreso bajo y con ingreso alto) y 2↔4 (lo mismo en el sur).
Son zonas justo en la frontera, que K-Means asignó a un lado por muy poco. El grupo 5 tiene precision 1,000
(cuando dice "muy rico", siempre acierta), pero se le escapan 2 de 89 zonas (recall 0,978).

**La importancia de las variables** dice cuánto ha usado el árbol cada columna para decidir: el **ingreso** pesa
la mitad, seguido de la latitud. La longitud se usa poco, porque California es un estado alargado que va de
noroeste a sureste, y la latitud ya captura casi toda la idea de "norte o sur".

## Paso 11. Random Forest (`02_modelo/random_forest.py`)

### Cómo funciona, sin fórmulas

Un Random Forest (bosque aleatorio) es **un montón de árboles distintos que votan**. Cada árbol:

- se entrena con una **muestra al azar** del train (con repetición: algunas zonas salen dos veces y otras ninguna), y
- en cada pregunta solo puede elegir entre **algunas variables al azar**.

Así cada árbol se equivoca de forma diferente, y al votar **los errores individuales se compensan**.
Es la "sabiduría de la multitud": muchos opinantes regulares, pero independientes, suelen acertar más que uno solo muy bueno.

### 11.1 Hiperparámetros probados (validación cruzada, igual que antes)

- `n_estimators`: cuántos árboles hay en el bosque → 50, 100, 200.
- `max_depth`: profundidad máxima de cada árbol → 8, 12, sin límite.
- `max_features`: cuántas variables puede mirar cada pregunta → `sqrt` (√3 ≈ 1 variable al azar) o `None` (las 3).

Son 18 combinaciones × 5 particiones = 90 entrenamientos (≈ 34 segundos en total).

**Ganador:** `n_estimators=200`, `max_depth=None`, `max_features="sqrt"` → F1 macro en validación **0,9933**
(el árbol obtuvo 0,9902).

Qué enseña la tabla completa (`02_modelo/random_forest/busqueda_hiperparametros.csv`):

- **`max_features="sqrt"` gana siempre a `None`.** Obligar a cada árbol a mirar una sola variable al azar los
  hace **más distintos entre sí**, y la votación funciona mejor cuanto más diversos son los opinantes.
- **Más árboles ayuda, pero muy poco** (de 50 a 200 árboles: de 0,9928 a 0,9933). Las mejoras se agotan pronto.
- Limitar la profundidad a 8 empeora un poco, por el mismo motivo que en el árbol: aquí no hay ruido que evitar.

### 11.2 Resultado en test

| Métrica | Valor |
|---|---|
| Accuracy test | **99,52 %** (20 errores de 4 128) |
| F1 macro test | **0,9927** |
| Importancia de las variables | Ingreso 0,45 · Latitud 0,28 · Longitud 0,27 |

![Matriz de confusión del Random Forest](02_modelo/random_forest/matriz_confusion.png)

## Paso 12. Comparación: árbol vs Random Forest

| | Árbol de decisión | Random Forest |
|---|---|---|
| F1 macro (validación cruzada) | 0,9902 | **0,9933** |
| Accuracy test | 99,47 % | **99,52 %** |
| F1 macro test | 0,9925 | **0,9927** |
| Errores en test | 22 | **20** |
| Reglas (hojas) totales | **117** | 47 847 |
| Tamaño del modelo guardado | **≈ 28 KB** | ≈ 2,1 MB (comprimido) |
| ¿Se puede explicar una predicción? | **Sí, siguiendo las preguntas** | No directamente: votan 200 árboles |

**F1 por grupo (test):**

| Grupo | Árbol | Random Forest |
|---|---|---|
| 0 · Valle Central, ingreso bajo | 0,990 | **0,994** |
| 1 · Norte, ingreso bajo-medio | 0,994 | **0,995** |
| 2 · Sur, ingreso bajo-medio | **0,998** | 0,998 |
| 3 · Norte, ingreso medio-alto | 0,990 | **0,992** |
| 4 · Sur, ingreso medio-alto | **0,995** | 0,994 |
| 5 · Ingresos muy altos | **0,989** | 0,983 |

### ¿Dónde se equivocan?

![Mapa de errores](02_modelo/random_forest/mapa_errores.png)

- **9 zonas** las fallan **los dos** modelos (cruces negras): son casos realmente frontera, casi a la misma distancia
  de dos centros de K-Means.
- El resto de errores son **distintos** en cada modelo (13 solo del árbol, 11 solo del bosque). Cada uno corta las
  fronteras de forma ligeramente diferente.
- Los errores aparecen **justo donde se mezclan los grupos en el mapa**: la Bahía de San Francisco, Los Ángeles y el
  borde entre el Valle Central y el norte.

![Importancia de las variables](02_modelo/random_forest/importancia_variables.png)

**Importancia de variables:** los dos modelos coinciden en que el **ingreso es lo más importante**. El Random Forest
reparte más el peso hacia la longitud porque, con `max_features="sqrt"`, muchas veces se ve **obligado** a usar
la longitud aunque la latitud fuese mejor. No es que la longitud "importe más", sino que el bosque la usa más
por su manera de construirse. **Lección: la importancia de variables describe al modelo, no a la realidad.**

### Conclusión final

1. **Los dos modelos aprenden casi a la perfección** la segmentación de K-Means (≈ 99,5 % en datos nunca vistos).
   Es lo esperado: las fronteras de K-Means son rectas y las etiquetas no tienen ruido.
2. **El Random Forest gana, pero por muy poco**: 2 errores menos de 4 128 (+0,05 puntos), a cambio de un modelo
   con **400 veces más reglas** (47 847 hojas frente a 117) que no se puede leer. Además, en el grupo 5 (el más pequeño) es ligeramente peor.
3. **Recomendación: el Árbol de decisión.** Para este problema la diferencia de precisión es irrelevante, y el árbol
   permite **explicar cada predicción** con reglas que coinciden con lo que vimos en los gráficos
   (norte/sur → ingreso bajo/alto → valle/costa). Un Random Forest tendría sentido en un problema con datos reales
   y ruidosos, donde un solo árbol sí sobreajustaría y la votación de muchos árboles marcaría la diferencia.

### Resumen de todo el proceso

1. **Mirar los datos** antes de nada (nulos, duplicados, escalas).
2. **Separar train/test** al principio y **no tocar el test** hasta el final.
3. **No supervisado (K-Means)** para descubrir grupos → nueva columna `cluster`.
4. **Interpretar** los grupos con tablas y gráficos.
5. **Elegir el modelo** pensando en la forma del problema y en lo que necesitamos (precisión o explicación).
6. **Ajustar hiperparámetros con validación cruzada**, nunca con el test.
7. **Evaluar en test** con métricas que no se dejen engañar por los grupos pequeños (F1 macro, matriz de confusión).
8. **Comparar** y decidir sabiendo qué se gana y qué se pierde con cada opción.
