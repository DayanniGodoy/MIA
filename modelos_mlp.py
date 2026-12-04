"""
=============================================================================
PROYECTO 3 - REDES NEURONALES MULTICAPA (PEÑOLES)
modelos_mlp.py: modelos y métricas compartidos (Personas 2 y 3)
=============================================================================
Mismo código que el notebook (secciones ADALINE / MLP 1 / MLP 2), en un módulo
para que los modelos guardados con joblib se puedan cargar desde cualquier
script (mlp2_evaluacion.py, simulacion.py, main.py).

    from modelos_mlp import HORIZONTES, Adaline, contar_pesos, entrenar_mlp, metricas, rmse_prom
"""
import copy
import warnings

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor

warnings.filterwarnings("ignore")

HORIZONTES = [f"k+{i}" for i in range(1, 6)]


# -------------------------------------------------------------------------
# Métricas
# -------------------------------------------------------------------------
def metricas(Y_real, P_real):
    """RMSE, MAE y acierto direccional por horizonte (y promedio), en rendimientos reales."""
    Y_real, P_real = np.asarray(Y_real), np.asarray(P_real)
    err = Y_real - P_real
    t = pd.DataFrame({
        "RMSE": np.sqrt((err ** 2).mean(axis=0)),
        "MAE": np.abs(err).mean(axis=0),
        "Acierto direccional": (np.sign(P_real) == np.sign(Y_real)).mean(axis=0),
    }, index=HORIZONTES)
    t.loc["promedio"] = t.mean()
    return t


def rmse_prom(Y, P):
    """RMSE promedio de los 5 horizontes (P puede ser un número, p. ej. 0 = predecir 0)."""
    return np.sqrt(((np.asarray(Y) - P) ** 2).mean(axis=0)).mean()


def contar_pesos(modelo):
    """Número de parámetros (pesos + sesgos) del modelo."""
    if isinstance(modelo, Adaline):
        return int(modelo.W.size + modelo.b.size)
    return int(sum(c.size for c in modelo.coefs_) + sum(b.size for b in modelo.intercepts_))


# -------------------------------------------------------------------------
# ADALINE: neurona(s) lineal(es) con gradiente descendente (regla delta)
# -------------------------------------------------------------------------
class Adaline:
    """Neurona(s) lineal(es) entrenada(s) con gradiente descendente por lote y early stopping."""

    def __init__(self, lr=0.01, epocas=5000, paciencia=100, seed=0):
        self.lr, self.epocas, self.paciencia, self.seed = lr, epocas, paciencia, seed

    def fit(self, X, Y, Xv=None, Yv=None):
        X, Y = np.asarray(X), np.asarray(Y)
        rng = np.random.default_rng(self.seed)
        N, p = X.shape
        self.W = rng.normal(0, 0.01, size=(p, Y.shape[1]))
        self.b = np.zeros(Y.shape[1])
        self.hist = {"train": [], "val": []}
        mejor, mejor_W, mejor_b, sin_mejora = np.inf, self.W.copy(), self.b.copy(), 0
        for _ in range(self.epocas):
            E = X @ self.W + self.b - Y
            self.W -= self.lr * (X.T @ E) / N
            self.b -= self.lr * E.mean(axis=0)
            self.hist["train"].append(0.5 * np.mean(np.sum((X @ self.W + self.b - Y) ** 2, axis=1)))
            if Xv is not None:
                jv = 0.5 * np.mean(np.sum((self.predict(Xv) - np.asarray(Yv)) ** 2, axis=1))
                self.hist["val"].append(jv)
                if jv < mejor - 1e-10:
                    mejor, mejor_W, mejor_b, sin_mejora = jv, self.W.copy(), self.b.copy(), 0
                else:
                    sin_mejora += 1
                    if sin_mejora >= self.paciencia:
                        break
        if Xv is not None:
            self.W, self.b = mejor_W, mejor_b
        self.epocas_usadas = len(self.hist["train"])
        self.mejor_epoca = int(np.argmin(self.hist["val"])) + 1 if Xv is not None else self.epocas_usadas
        return self

    def predict(self, X):
        return np.asarray(X) @ self.W + self.b


# -------------------------------------------------------------------------
# MLP con early stopping CRONOLÓGICO (sobre el conjunto de validación real)
# -------------------------------------------------------------------------
def entrenar_mlp(X_train, Y_train, X_val, Y_val, oculta, alpha, activacion="tanh",
                 lr=1e-3, seed=0, max_epocas=300, paciencia=25):
    """
    Entrena una MLP época por época con partial_fit y se queda con la red de menor
    error en validación. No se usa early_stopping=True de sklearn porque toma una
    parte ALEATORIA del entrenamiento y rompería el orden cronológico.
    """
    mlp = MLPRegressor(hidden_layer_sizes=oculta, activation=activacion, solver="adam",
                       alpha=alpha, learning_rate_init=lr, batch_size=32, random_state=seed)
    mejor, mejor_mlp, sin_mejora = np.inf, None, 0
    hist = {"train": [], "val": []}
    for _ in range(max_epocas):
        mlp.partial_fit(X_train, Y_train)
        ltr = np.mean((mlp.predict(X_train) - Y_train) ** 2)
        lva = np.mean((mlp.predict(X_val) - Y_val) ** 2)
        hist["train"].append(ltr)
        hist["val"].append(lva)
        if lva < mejor - 1e-7:
            mejor, mejor_mlp, sin_mejora = lva, copy.deepcopy(mlp), 0
        else:
            sin_mejora += 1
            if sin_mejora >= paciencia:
                break
    mejor_mlp.hist = hist
    mejor_mlp.mejor_epoca = int(np.argmin(hist["val"])) + 1
    return mejor_mlp
