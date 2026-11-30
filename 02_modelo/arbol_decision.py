"""
Paso 2a: Clasificador de Árbol de Decisión que predice el "cluster" de una zona
a partir de Latitude, Longitude y MedInc.

Usa los datos generados en 01_categorizacion/. Ejecutar desde la raíz:
    python 02_modelo/arbol_decision.py
"""
from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, f1_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree

RAIZ = Path(__file__).resolve().parent.parent
ENTRADA = RAIZ / "01_categorizacion"
SALIDA = Path(__file__).resolve().parent / "arbol_decision"
SALIDA.mkdir(exist_ok=True)
SEMILLA = 42
COLUMNAS = ["Latitude", "Longitude", "MedInc"]
CLASES = [str(c) for c in range(6)]

# ---------------------------------------------------------------
# 1. Cargar train y test con su etiqueta "cluster"
# ---------------------------------------------------------------
train = pd.read_csv(ENTRADA / "train_con_cluster.csv")
test = pd.read_csv(ENTRADA / "test_con_cluster.csv")
X_train, y_train = train[COLUMNAS], train["cluster"].astype("category")
X_test, y_test = test[COLUMNAS], test["cluster"].astype("category")

# ---------------------------------------------------------------
# 2. Modelo base: árbol sin límites (para ver el sobreajuste)
# ---------------------------------------------------------------
base = DecisionTreeClassifier(random_state=SEMILLA).fit(X_train, y_train)
base_res = {
    "profundidad": int(base.get_depth()),
    "hojas": int(base.get_n_leaves()),
    "acc_train": accuracy_score(y_train, base.predict(X_train)),
    "acc_test": accuracy_score(y_test, base.predict(X_test)),
}
print("Árbol sin límites:", base_res)

# ---------------------------------------------------------------
# 3. Buscar los mejores hiperparámetros con validación cruzada (solo train)
# ---------------------------------------------------------------
rejilla = {
    "max_depth": [2, 3, 4, 5, 6, 8, 10, 12, 15, None],
    "min_samples_leaf": [1, 5, 10, 20],
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEMILLA)
busqueda = GridSearchCV(DecisionTreeClassifier(random_state=SEMILLA), rejilla,
                        cv=cv, scoring="f1_macro", n_jobs=-1, return_train_score=True)
busqueda.fit(X_train, y_train)
modelo = busqueda.best_estimator_
print("Mejores hiperparámetros:", busqueda.best_params_,
      "| F1 macro en validación cruzada:", round(busqueda.best_score_, 4))

# Curva de profundidad (con min_samples_leaf óptimo) para la lección
res = pd.DataFrame(busqueda.cv_results_)
res = res[res["param_min_samples_leaf"] == busqueda.best_params_["min_samples_leaf"]].copy()
res["max_depth"] = res["param_max_depth"].apply(lambda d: "sin límite" if pd.isna(d) else str(int(d)))
curva = res[["max_depth", "mean_train_score", "mean_test_score"]].round(4)
print("\nCurva de profundidad:\n", curva.to_string(index=False))

# ---------------------------------------------------------------
# 4. Evaluar en test (el "examen" que el modelo nunca ha visto)
# ---------------------------------------------------------------
pred = modelo.predict(X_test)
metricas = {
    "modelo": "Árbol de decisión",
    "mejores_parametros": {k: (None if v is None else int(v)) for k, v in busqueda.best_params_.items()},
    "profundidad": int(modelo.get_depth()),
    "hojas": int(modelo.get_n_leaves()),
    "acc_train": round(accuracy_score(y_train, modelo.predict(X_train)), 4),
    "acc_test": round(accuracy_score(y_test, pred), 4),
    "f1_macro_test": round(f1_score(y_test, pred, average="macro"), 4),
    "importancia_variables": dict(zip(COLUMNAS, modelo.feature_importances_.round(4).tolist())),
    "arbol_sin_limites": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in base_res.items()},
}
informe = classification_report(y_test, pred, digits=3)
print("\nInforme en test:\n", informe)
print(json.dumps(metricas, indent=2, ensure_ascii=False))

# ---------------------------------------------------------------
# 5. Guardar modelo, métricas y reglas
# ---------------------------------------------------------------
joblib.dump(modelo, SALIDA / "arbol_decision.joblib")
(SALIDA / "metricas.json").write_text(json.dumps(metricas, indent=2, ensure_ascii=False), encoding="utf-8")
(SALIDA / "informe_clasificacion.txt").write_text(informe, encoding="utf-8")
(SALIDA / "reglas_arbol.txt").write_text(
    export_text(modelo, feature_names=COLUMNAS, decimals=2), encoding="utf-8")
curva.to_csv(SALIDA / "curva_profundidad.csv", index=False)

# ---------------------------------------------------------------
# 6. Gráficos
# ---------------------------------------------------------------
# 6a. Matriz de confusión
fig, ax = plt.subplots(figsize=(6, 5))
ConfusionMatrixDisplay.from_predictions(y_test, pred, ax=ax, cmap="Blues", colorbar=False)
ax.set_title("Árbol de decisión · matriz de confusión (test)", loc="left", fontsize=11)
ax.set_xlabel("Grupo predicho")
ax.set_ylabel("Grupo real")
fig.tight_layout()
fig.savefig(SALIDA / "matriz_confusion.png", dpi=130)
plt.close(fig)

# 6b. Primeros niveles del árbol (los que se pueden leer)
fig, ax = plt.subplots(figsize=(20, 8))
plot_tree(modelo, max_depth=2, feature_names=COLUMNAS, class_names=CLASES,
          filled=True, rounded=True, impurity=False, proportion=True, fontsize=9, ax=ax)
ax.set_title("Árbol de decisión · primeros 3 niveles", loc="left")
fig.tight_layout()
fig.savefig(SALIDA / "arbol_primeros_niveles.png", dpi=110)
plt.close(fig)

# 6c. Curva de profundidad: train vs validación
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(curva["max_depth"], curva["mean_train_score"], marker="o", lw=2, color="#257de0", label="Train")
ax.plot(curva["max_depth"], curva["mean_test_score"], marker="s", lw=2, color="#f47230", label="Validación")
ax.set_xlabel("Profundidad máxima del árbol")
ax.set_ylabel("F1 macro")
ax.set_title("¿Cuánto debe crecer el árbol?", loc="left", fontsize=11)
ax.grid(color="#e6e6e6", lw=0.6)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(SALIDA / "curva_profundidad.png", dpi=130)
plt.close(fig)

print("\nArchivos guardados en", SALIDA)
