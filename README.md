# Segmentación de viviendas de California con K-Means

Proyecto educativo de Machine Learning que agrupa las zonas residenciales de California según su
**ubicación geográfica** y su **ingreso medio**, y entrena después modelos supervisados capaces de
predecir a qué grupo pertenece una zona nueva.

El proceso completo está explicado paso a paso, pensando en personas sin experiencia previa en
Machine Learning, en **[leccion.md](leccion.md)**.

![Grupos de K-Means sobre el mapa de California](01_categorizacion/grafico_mapa_clusters.png)

---

## Objetivo

1. **Segmentar (no supervisado):** descubrir 6 grupos de zonas similares con **K-Means** usando
   `Latitude`, `Longitude` y `MedInc`, y guardar el grupo en una nueva columna categórica `cluster`.
2. **Clasificar (supervisado):** entrenar un **Árbol de decisión** y un **Random Forest** que predigan
   `cluster` a partir de esas mismas variables, y comparar ambos modelos.

## Datos

- **Fuente:** [California Housing (housing.csv)](https://breathecode.herokuapp.com/asset/internal-link?id=809&path=housing.csv),
  basado en el censo de EE. UU. de 1990. Hay una copia en [`datos/housing.csv`](datos/housing.csv).
- **Tamaño:** 20 640 bloques censales y 9 columnas, de las que se usan 3:

| Variable | Descripción |
|---|---|
| `Latitude` | Latitud del bloque censal (grados) |
| `Longitude` | Longitud del bloque censal (grados) |
| `MedInc` | Ingreso mediano de los hogares, en decenas de miles de dólares |

## Metodología

| Fase | Decisión principal | Motivo |
|---|---|---|
| Limpieza | Sin nulos; se conservan 5 duplicados | Son registros reales y su efecto es despreciable |
| Partición | Train/test 80/20 (`random_state=42`) | Evaluar con datos que el modelo no ha visto |
| Escalado | No se aplica | Las tres variables tienen una desviación típica similar (≈ 2) |
| K-Means | `k=6`, `n_init=10`, entrenado solo con train | Evitar fugas de información del test |
| Columna `cluster` | Tipo `category`, valores 0–5 ordenados por el ingreso del centroide | Etiquetas estables e interpretables |
| Ajuste de modelos | `GridSearchCV` con validación cruzada estratificada de 5 particiones | Elegir hiperparámetros sin usar el test |
| Métrica | F1 macro, con apoyo de la matriz de confusión | Los grupos están desequilibrados (del 2 % al 34 %) |

## Resultados

### Segmentos encontrados

| `cluster` | Región | Ingreso medio | % zonas |
|---|---|---|---|
| 0 | Valle Central | 2,69 | 8,2 % |
| 1 | Norte (Sacramento, Bahía, norte rural) | 2,83 | 23,7 % |
| 2 | Sur (Los Ángeles, San Diego, interior) | 2,89 | 34,1 % |
| 3 | Norte / Bahía de San Francisco | 5,51 | 13,6 % |
| 4 | Sur / Los Ángeles y costa | 5,59 | 18,3 % |
| 5 | Ingresos muy altos (Bahía y Los Ángeles) | 11,12 | 2,1 % |

### Comparación de modelos (conjunto de test, 4 128 zonas)

| Modelo | Accuracy | F1 macro | Errores | Reglas (hojas) |
|---|---|---|---|---|
| **Árbol de decisión** (`max_depth=12`) | 99,47 % | 0,9925 | 22 | 117 |
| Random Forest (200 árboles, `max_features="sqrt"`) | 99,52 % | 0,9927 | 20 | 47 847 |

**Modelo recomendado: Árbol de decisión.** Consigue prácticamente la misma precisión que el Random
Forest con un modelo mucho más pequeño y totalmente interpretable. La variable más influyente en
ambos modelos es el ingreso medio.

## Estructura del repositorio

```
.
├── datos/
│   └── housing.csv                    # Dataset original
├── 01_categorizacion/                 # Fase 1: segmentación con K-Means
│   ├── categorizacion.py
│   ├── train_con_cluster.csv / test_con_cluster.csv
│   ├── resumen_clusters.csv
│   ├── kmeans.joblib
│   └── grafico_*.png
├── 02_modelo/                         # Fase 2: modelos supervisados
│   ├── arbol_decision.py
│   ├── arbol_decision/                # Modelo, métricas, reglas y gráficos
│   ├── random_forest.py
│   └── random_forest/                 # Modelo, métricas, comparación y gráficos
├── leccion.md                         # Explicación didáctica de todo el proceso
├── requirements.txt
└── README.md
```

## Cómo ejecutarlo

Requisitos: Python 3.11 o superior.

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Ejecutar las fases en orden, desde la raíz del repositorio
python 01_categorizacion/categorizacion.py
python 02_modelo/arbol_decision.py
python 02_modelo/random_forest.py
```

Cada script regenera los archivos de su carpeta. Todos los procesos aleatorios usan
`random_state=42`, así que los resultados son reproducibles.

### Usar un modelo entrenado

```python
import joblib
import pandas as pd

modelo = joblib.load("02_modelo/arbol_decision/arbol_decision.joblib")
zona = pd.DataFrame([{"Latitude": 37.77, "Longitude": -122.42, "MedInc": 6.5}])
print(modelo.predict(zona))  # -> [3]  (Bahía de San Francisco, ingresos medio-altos)
```

## Tecnologías

Python · pandas · NumPy · scikit-learn · Matplotlib · joblib
