"""
Paso 1: Categorización de viviendas de California con K-Means.

Lee datos/housing.csv, se queda con Latitude, Longitude y MedInc,
separa train/test (80/20), entrena K-Means con 6 grupos y guarda
la columna "cluster" en ambos conjuntos. Genera los gráficos de puntos.

Ejecutar desde la raíz del proyecto:
    python 01_categorizacion/categorizacion.py
"""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split

RAIZ = Path(__file__).resolve().parent.parent
CARPETA = Path(__file__).resolve().parent
SEMILLA = 42
N_GRUPOS = 6
COLUMNAS = ["Latitude", "Longitude", "MedInc"]

# Paleta categórica (6 colores) + una forma distinta por grupo,
# para que el gráfico se pueda leer aunque no se distingan bien los colores.
COLORES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
FORMAS = ["o", "s", "^", "D", "v", "P"]

# ---------------------------------------------------------------
# 1. Cargar datos y quedarnos solo con las columnas que interesan
# ---------------------------------------------------------------
df = pd.read_csv(RAIZ / "datos" / "housing.csv")
print("Tamaño original:", df.shape)
df = df[COLUMNAS]

print("\nValores nulos por columna:\n", df.isna().sum())
print("\nFilas duplicadas:", df.duplicated().sum())
print("\nResumen estadístico:\n", df.describe().round(2))

# ---------------------------------------------------------------
# 2. Separar train (80 %) y test (20 %)
# ---------------------------------------------------------------
X_train, X_test = train_test_split(df, test_size=0.2, random_state=SEMILLA)
X_train = X_train.copy()
X_test = X_test.copy()
print(f"\nTrain: {len(X_train)} filas | Test: {len(X_test)} filas")

# ---------------------------------------------------------------
# 3. Entrenar K-Means SOLO con train
# ---------------------------------------------------------------
kmeans = KMeans(n_clusters=N_GRUPOS, n_init=10, random_state=SEMILLA)
kmeans.fit(X_train[COLUMNAS])

# ---------------------------------------------------------------
# 4. Re-numerar los grupos de forma estable: 0 = ingreso medio más bajo,
#    5 = ingreso medio más alto (según el centroide de cada grupo).
#    K-Means numera los grupos al azar; así el número tiene sentido.
# ---------------------------------------------------------------
centroides = pd.DataFrame(kmeans.cluster_centers_, columns=COLUMNAS)
orden = centroides["MedInc"].sort_values().index.tolist()
mapa = {viejo: nuevo for nuevo, viejo in enumerate(orden)}

CATEGORIAS = list(range(N_GRUPOS))
for datos in (X_train, X_test):
    etiquetas = pd.Series(kmeans.predict(datos[COLUMNAS]), index=datos.index).map(mapa)
    datos["cluster"] = pd.Categorical(etiquetas, categories=CATEGORIAS)

centroides = centroides.loc[orden].reset_index(drop=True)
centroides.index.name = "cluster"

# ---------------------------------------------------------------
# 5. Resumen de cada grupo
# ---------------------------------------------------------------
resumen = (
    X_train.groupby("cluster", observed=True)
    .agg(
        viviendas=("MedInc", "size"),
        lat_media=("Latitude", "mean"),
        lon_media=("Longitude", "mean"),
        ingreso_medio=("MedInc", "mean"),
        ingreso_min=("MedInc", "min"),
        ingreso_max=("MedInc", "max"),
    )
    .round(2)
)
resumen["%_train"] = (resumen["viviendas"] / len(X_train) * 100).round(1)
print("\nResumen por grupo (train):\n", resumen)
print("\nReparto en test (%):\n",
      (X_test["cluster"].value_counts(normalize=True).sort_index() * 100).round(1))

# ---------------------------------------------------------------
# 6. Guardar resultados
# ---------------------------------------------------------------
X_train.to_csv(CARPETA / "train_con_cluster.csv", index=False)
X_test.to_csv(CARPETA / "test_con_cluster.csv", index=False)
resumen.to_csv(CARPETA / "resumen_clusters.csv")
joblib.dump({"modelo": kmeans, "mapa_etiquetas": mapa}, CARPETA / "kmeans.joblib")

# ---------------------------------------------------------------
# 7. Gráficos de puntos
# ---------------------------------------------------------------
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6})


def dibujar(ax, datos, x, y, alpha=0.5, tam=6):
    for c in CATEGORIAS:
        sub = datos[datos["cluster"] == c]
        ax.scatter(sub[x], sub[y], s=tam, alpha=alpha, color=COLORES[c],
                   marker=FORMAS[c], linewidths=0, label=f"Grupo {c}")


# 7a. Mapa: longitud vs latitud (train) + centroides
fig, ax = plt.subplots(figsize=(8, 8))
dibujar(ax, X_train, "Longitude", "Latitude")
DESPLAZ = {2: (10, -18), 4: (-70, 10)}  # evita que se pisen las etiquetas del sur
for c, fila in centroides.iterrows():
    ax.scatter(fila["Longitude"], fila["Latitude"], s=160, color=COLORES[c],
               marker=FORMAS[c], edgecolors="white", linewidths=2, zorder=3)
    ax.annotate(f"G{c} · {fila['MedInc']:.1f}", (fila["Longitude"], fila["Latitude"]),
                xytext=DESPLAZ.get(c, (8, 8)), textcoords="offset points", fontsize=9, color="#222",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
ax.set_xlabel("Longitud")
ax.set_ylabel("Latitud")
ax.set_title("Grupos de K-Means sobre el mapa de California (train)\n"
             "Etiqueta: grupo · ingreso medio del centroide (decenas de miles de $)",
             loc="left", fontsize=11)
ax.legend(markerscale=3, frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(CARPETA / "grafico_mapa_clusters.png", dpi=130)
plt.close(fig)

# 7b. Tres vistas: mapa, ingreso vs latitud, ingreso vs longitud; train y test
fig, axes = plt.subplots(2, 3, figsize=(16, 10), sharex="col", sharey="col")
vistas = [("Longitude", "Latitude"), ("Latitude", "MedInc"), ("Longitude", "MedInc")]
nombres = {"Longitude": "Longitud", "Latitude": "Latitud", "MedInc": "Ingreso medio"}
for fila_ax, (datos, nombre) in zip(axes, [(X_train, "Train"), (X_test, "Test")]):
    for ax, (x, y) in zip(fila_ax, vistas):
        dibujar(ax, datos, x, y, alpha=0.4, tam=4)
        ax.set_xlabel(nombres[x])
        ax.set_ylabel(nombres[y])
        ax.set_title(f"{nombre}: {nombres[y]} vs {nombres[x]}", loc="left", fontsize=10)
axes[0, 0].legend(markerscale=3, frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(CARPETA / "grafico_vistas_train_test.png", dpi=110)
plt.close(fig)

print("\nArchivos guardados en", CARPETA)
