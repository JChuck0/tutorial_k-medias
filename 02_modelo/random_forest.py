"""
Paso 2b: Clasificador Random Forest que predice el "cluster" de una zona
a partir de Latitude, Longitude y MedInc, y comparación con el árbol de decisión.

Requiere haber ejecutado antes 02_modelo/arbol_decision.py. Ejecutar desde la raíz:
    python 02_modelo/random_forest.py
"""
from pathlib import Path
import json
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold

RAIZ = Path(__file__).resolve().parent.parent
ENTRADA = RAIZ / "01_categorizacion"
CARPETA_ARBOL = Path(__file__).resolve().parent / "arbol_decision"
SALIDA = Path(__file__).resolve().parent / "random_forest"
SALIDA.mkdir(exist_ok=True)
SEMILLA = 42
COLUMNAS = ["Latitude", "Longitude", "MedInc"]

# ---------------------------------------------------------------
# 1. Cargar los mismos datos que el árbol (mismo train, mismo test)
# ---------------------------------------------------------------
train = pd.read_csv(ENTRADA / "train_con_cluster.csv")
test = pd.read_csv(ENTRADA / "test_con_cluster.csv")
X_train, y_train = train[COLUMNAS], train["cluster"].astype("category")
X_test, y_test = test[COLUMNAS], test["cluster"].astype("category")

# ---------------------------------------------------------------
# 2. Buscar hiperparámetros con validación cruzada (solo train)
# ---------------------------------------------------------------
rejilla = {
    "n_estimators": [50, 100, 200],
    "max_depth": [8, 12, None],
    "max_features": ["sqrt", None],
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
busqueda = GridSearchCV(RandomForestClassifier(random_state=SEMILLA, n_jobs=-1), rejilla,
                        cv=cv, scoring="f1_macro", n_jobs=1, return_train_score=True)
t0 = time.perf_counter()
busqueda.fit(X_train, y_train)
print(f"Búsqueda terminada en {time.perf_counter() - t0:.1f} s")
modelo = busqueda.best_estimator_
print("Mejores hiperparámetros:", busqueda.best_params_,
      "| F1 macro en validación cruzada:", round(busqueda.best_score_, 4))

tabla = pd.DataFrame(busqueda.cv_results_)[
    ["param_n_estimators", "param_max_depth", "param_max_features",
     "mean_train_score", "mean_test_score", "mean_fit_time"]
].sort_values("mean_test_score", ascending=False).round(4)
tabla.columns = ["n_estimators", "max_depth", "max_features", "f1_train", "f1_validacion", "seg_entreno"]
print("\nResultados de la búsqueda:\n", tabla.to_string(index=False))

# ---------------------------------------------------------------
# 3. Evaluar en test
# ---------------------------------------------------------------
t0 = time.perf_counter()
pred = modelo.predict(X_test)
seg_pred = time.perf_counter() - t0
mp = busqueda.best_params_
metricas = {
    "modelo": "Random Forest",
    "mejores_parametros": {k: (v if isinstance(v, (str, type(None))) else int(v)) for k, v in mp.items()},
    "f1_macro_cv": round(busqueda.best_score_, 4),
    "acc_train": round(accuracy_score(y_train, modelo.predict(X_train)), 4),
    "acc_test": round(accuracy_score(y_test, pred), 4),
    "f1_macro_test": round(f1_score(y_test, pred, average="macro"), 4),
    "importancia_variables": dict(zip(COLUMNAS, modelo.feature_importances_.round(4).tolist())),
    "hojas_totales": int(sum(a.get_n_leaves() for a in modelo.estimators_)),
    "seg_prediccion_test": round(seg_pred, 3),
}
informe = classification_report(y_test, pred, digits=3)
print("\nInforme en test:\n", informe)
print(json.dumps(metricas, indent=2, ensure_ascii=False))

# ---------------------------------------------------------------
# 4. Guardar
# ---------------------------------------------------------------
joblib.dump(modelo, SALIDA / "random_forest.joblib", compress=3)
(SALIDA / "metricas.json").write_text(json.dumps(metricas, indent=2, ensure_ascii=False), encoding="utf-8")
(SALIDA / "informe_clasificacion.txt").write_text(informe, encoding="utf-8")
tabla.to_csv(SALIDA / "busqueda_hiperparametros.csv", index=False)

# ---------------------------------------------------------------
# 5. Comparación con el árbol de decisión
# ---------------------------------------------------------------
arbol = joblib.load(CARPETA_ARBOL / "arbol_decision.joblib")
met_arbol = json.loads((CARPETA_ARBOL / "metricas.json").read_text(encoding="utf-8"))
pred_arbol = arbol.predict(X_test)

f1_clase = pd.DataFrame({
    "Árbol": f1_score(y_test, pred_arbol, average=None),
    "Random Forest": f1_score(y_test, pred, average=None),
}, index=[f"Grupo {c}" for c in range(6)]).round(4)
comparacion = pd.DataFrame({
    "Árbol": [met_arbol["acc_test"], met_arbol["f1_macro_test"], int((pred_arbol != y_test).sum()),
              met_arbol["hojas"]],
    "Random Forest": [metricas["acc_test"], metricas["f1_macro_test"], int((pred != y_test).sum()),
                      metricas["hojas_totales"]],
}, index=["Accuracy test", "F1 macro test", "Errores en test (de 4128)", "Hojas (reglas) totales"],
    dtype=object)
# ¿En qué zonas fallan? ¿Fallan en las mismas?
fallos_ambos = int(((pred_arbol != y_test) & (pred != y_test)).sum())
print("\nComparación:\n", comparacion)
print("\nF1 por grupo:\n", f1_clase)
print("Zonas en las que fallan los dos modelos:", fallos_ambos)
comparacion.to_csv(SALIDA / "comparacion_modelos.csv")
f1_clase.to_csv(SALIDA / "comparacion_f1_por_grupo.csv")

# ---------------------------------------------------------------
# 6. Gráficos
# ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax, cmap="Blues", colorbar=False)
ax.set_title("Random Forest · matriz de confusión (test)", loc="left", fontsize=11)
ax.set_xlabel("Grupo predicho")
ax.set_ylabel("Grupo real")
fig.tight_layout()
fig.savefig(SALIDA / "matriz_confusion.png", dpi=130)
plt.close(fig)

# Importancia de variables: árbol vs bosque (barras agrupadas)
imp = pd.DataFrame({"Árbol": arbol.feature_importances_, "Random Forest": modelo.feature_importances_},
                   index=["Latitud", "Longitud", "Ingreso medio"])
fig, ax = plt.subplots(figsize=(7, 4))
x = np.arange(len(imp))
for i, (col, color) in enumerate(zip(imp.columns, ["#257de0", "#f47230"])):
    barras = ax.bar(x + (i - 0.5) * 0.36, imp[col], width=0.34, color=color, label=col)
    ax.bar_label(barras, fmt="%.2f", fontsize=9, padding=2)
ax.set_xticks(x, imp.index)
ax.set_ylabel("Importancia (suma 1)")
ax.set_title("¿Qué variable usa más cada modelo para decidir?", loc="left", fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
ax.grid(axis="y", color="#e6e6e6", lw=0.6)
ax.set_axisbelow(True)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(SALIDA / "importancia_variables.png", dpi=130)
plt.close(fig)

# Mapa de los errores de ambos modelos sobre el test
fig, ax = plt.subplots(figsize=(7, 7))
ax.scatter(X_test["Longitude"], X_test["Latitude"], s=3, color="#cfcfcf", linewidths=0, label="Acierto")
for mascara, color, forma, nombre in [
    ((pred_arbol != y_test) & (pred == y_test), "#257de0", "o", "Falla solo el árbol"),
    ((pred_arbol == y_test) & (pred != y_test), "#f47230", "s", "Falla solo el Random Forest"),
    ((pred_arbol != y_test) & (pred != y_test), "#222222", "X", "Fallan los dos"),
]:
    sub = X_test[mascara]
    ax.scatter(sub["Longitude"], sub["Latitude"], s=40, color=color, marker=forma,
               edgecolors="white", linewidths=0.8, label=f"{nombre} ({mascara.sum()})", zorder=3)
ax.set_xlabel("Longitud")
ax.set_ylabel("Latitud")
ax.set_title("¿Dónde se equivocan los modelos? (test)", loc="left", fontsize=11)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="upper right", markerscale=1)
fig.tight_layout()
fig.savefig(SALIDA / "mapa_errores.png", dpi=130)
plt.close(fig)

print("\nArchivos guardados en", SALIDA)
