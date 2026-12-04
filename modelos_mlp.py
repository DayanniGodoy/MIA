"""
=============================================================================
PROYECTO 3 - REDES NEURONALES MULTICAPA (PEÑOLES)
modelos_mlp.py: modelos y métricas que comparten las Personas 2, 3 y 4
=============================================================================
Son las mismas funciones del notebook MIA_Proyecto3.ipynb (Persona 2), puestas
en un .py para que los modelos guardados con joblib se puedan volver a cargar:

    import joblib
    paquete = joblib.load("modelos/mejor_modelo.joblib")

- Adaline:       neurona lineal con gradiente descendente (Adaline.ipynb)
- entrenar_mlp:  MLPRegressor con Adam y early stopping cronológico (MLP_2.py)
- metricas:      RMSE, MAE y acierto direccional de k+1 a k+5
- contar_pesos:  número de pesos + bias de una red (Ex_Ej5.py)
"""
import copy

import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor

HORIZONTES = [f"k+{i}" for i in range(1, 6)]


# -------------------------------------------------------------------------
# 1. ADALINE (regla delta de Widrow-Hoff)
# -------------------------------------------------------------------------
class Adaline:
    """Neuronas lineales (una por horizonte) entrenadas con gradiente descendente."""

    def __init__(self, lr=0.01, epocas=5000, paciencia=100, seed=0):
        self.lr, self.epocas, self.paciencia, self.seed = lr, epocas, paciencia, seed

    def fit(self, X, Y, Xv, Yv):
        rng = np.random.default_rng(self.seed)
        m = X.shape[0]                                    # número de datos
        self.W = rng.normal(0, 0.01, size=(X.shape[1], Y.shape[1]))
        self.b = np.zeros(Y.shape[1])
        self.hist = {"train": [], "val": []}
        mejor, mejor_W, mejor_b, sin_mejora = np.inf, self.W.copy(), self.b.copy(), 0
        for ep in range(self.epocas):
            E = self.predict(X) - Y                       # error
            self.W -= self.lr * (X.T @ E) / m             # W(t+1) = W(t) - eta * dJ/dW
            self.b -= self.lr * E.mean(axis=0)
            self.hist["train"].append(0.5 * np.mean(np.sum((self.predict(X) - Y) ** 2, axis=1)))
            jv = 0.5 * np.mean(np.sum((self.predict(Xv) - Yv) ** 2, axis=1))
            self.hist["val"].append(jv)
            if jv < mejor - 1e-10:
                mejor, mejor_W, mejor_b, sin_mejora = jv, self.W.copy(), self.b.copy(), 0
            else:
                sin_mejora += 1
                if sin_mejora >= self.paciencia:
                    break
        self.W, self.b = mejor_W, mejor_b                 # pesos de la mejor época
        self.mejor_epoca = int(np.argmin(self.hist["val"])) + 1
        return self

    def predict(self, X):
        return X @ self.W + self.b


# -------------------------------------------------------------------------
# 2. Perceptrón multicapa con early stopping cronológico
# -------------------------------------------------------------------------
def entrenar_mlp(X, Y, Xv, Yv, oculta, alpha, activacion="tanh", lr=1e-3, seed=0,
                 max_epocas=300, paciencia=25):
    """
    Entrena época por época (partial_fit) y se queda con la red de menor error
    en validación. No se usa early_stopping=True de scikit-learn porque aparta
    datos al azar y rompería la partición cronológica.
    """
    red = MLPRegressor(hidden_layer_sizes=oculta, activation=activacion, solver="adam",
                       alpha=alpha, learning_rate_init=lr, batch_size=32, random_state=seed)
    mejor, mejor_red, sin_mejora = np.inf, None, 0
    hist = {"train": [], "val": []}
    for ep in range(max_epocas):
        red.partial_fit(X, Y)
        hist["train"].append(np.mean((red.predict(X) - Y) ** 2))
        hist["val"].append(np.mean((red.predict(Xv) - Yv) ** 2))
        if hist["val"][-1] < mejor - 1e-7:
            mejor, mejor_red, sin_mejora = hist["val"][-1], copy.deepcopy(red), 0
        else:
            sin_mejora += 1
            if sin_mejora >= paciencia:
                break
    mejor_red.hist = hist
    mejor_red.mejor_epoca = int(np.argmin(hist["val"])) + 1
    return mejor_red


def contar_pesos(modelo):
    """Número de pesos + bias del modelo."""
    if isinstance(modelo, Adaline):
        return modelo.W.size + modelo.b.size
    return sum(w.size for w in modelo.coefs_) + sum(b.size for b in modelo.intercepts_)


# -------------------------------------------------------------------------
# 3. Métricas
# -------------------------------------------------------------------------
def rmse_prom(Y, P):
    """RMSE promedio de los 5 horizontes (en escala normalizada, para elegir con validación)."""
    return np.sqrt(((Y - P) ** 2).mean(axis=0)).mean()


def metricas(Y_real, P_real):
    """RMSE, MAE y acierto direccional por horizonte y su promedio, en rendimientos reales."""
    E = Y_real - P_real
    t = pd.DataFrame({
        "RMSE": np.sqrt((E ** 2).mean(axis=0)),
        "MAE": np.abs(E).mean(axis=0),
        "Acierto direccional": (np.sign(P_real) == np.sign(Y_real)).mean(axis=0),
    }, index=HORIZONTES)
    t.loc["promedio"] = t.mean()
    return t
