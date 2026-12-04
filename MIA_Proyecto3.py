# Proyecto 3. Redes Neuronales Multicapa
# Predicción de los siguientes 5 rendimientos de PE&OLES.MX
# Valeria Esmer Lobo, Dayanni Godoy Rosales, Estephany Lisset Herrera Placencia, Maria Fernanda Vargas Vaca

import copy
import os
import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.stattools import acf, adfuller, pacf

import data_prep as dp
import modelos_mlp as mm
from modelos_mlp import contar_pesos
from simulacion import crear_simulador

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200, "display.max_columns", 20)
os.chdir(Path(__file__).resolve().parent)


# ----------------------------------------------------------------------
# 1. Datos
# ----------------------------------------------------------------------
crudos = dp.descargar_precios()
print(f"Periodo: {crudos.index[0].date()} a {crudos.index[-1].date()} | Filas crudas: {len(crudos)}")
print("\nDatos faltantes antes de alinear (por serie):")
print(crudos.isna().sum())

precios = dp.alinear_precios(crudos)
print(f"Días con precio de Peñoles (calendario BMV): {crudos['penoles'].notna().sum()}")
print(f"Días después de alinear y limpiar: {len(precios)} ({precios.index[0].date()} a {precios.index[-1].date()})")
print(f"Datos faltantes después de limpiar: {int(precios.isna().sum().sum())}")

(precios / precios.iloc[0] * 100).plot(figsize=(12, 5), lw=1)
plt.title("Precios en base 100 (primer día = 100)"); plt.ylabel("Índice"); plt.grid(alpha=0.3)
plt.show()
print(precios.tail())


# ----------------------------------------------------------------------
# 2. Estacionariedad (ADF)
# ----------------------------------------------------------------------
rend = dp.calcular_rendimientos(precios)

filas = []
for col in precios.columns:
    p_precio = adfuller(precios[col], autolag="AIC")[1]
    adf_rend, p_rend = adfuller(rend[col], autolag="AIC")[:2]
    filas.append({"Serie": col, "p-valor precio": p_precio,
                  "¿Precio estacionario?": "Sí" if p_precio < 0.05 else "No",
                  "Estadístico ADF rendimiento": adf_rend, "p-valor rendimiento": p_rend,
                  "¿Rendimiento estacionario?": "Sí" if p_rend < 0.05 else "No"})
tabla_adf = pd.DataFrame(filas).set_index("Serie")
print(tabla_adf.round(4))


# ----------------------------------------------------------------------
# 3. Correlación
# ----------------------------------------------------------------------
N = len(rend)
limite = 1.96 / np.sqrt(N)
print(f"Observaciones: {N} | Umbral de significancia al 95 %: ±{limite:.4f}")

corr = rend.corr()
fig, ax = plt.subplots(figsize=(7, 6))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=45, ha="right")
ax.set_yticks(range(len(corr)), corr.columns)
for i in range(len(corr)):
    for j in range(len(corr)):
        ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
plt.colorbar(im); plt.title("Correlación de rendimientos (mismo día)"); plt.tight_layout(); plt.show()

corr_penoles = corr["penoles"].drop("penoles").sort_values(ascending=False)
print("Correlación de cada exógena con Peñoles (mismo día):")
print(corr_penoles.round(3))

# Serie en el día k-i contra Peñoles en k+1
rezagos = range(0, 11)
cruzada = pd.DataFrame({col: [rend[col].shift(i).corr(rend["penoles"].shift(-1)) for i in rezagos]
                        for col in rend.columns}, index=[f"k-{i}" for i in rezagos])

cruzada.plot(kind="bar", figsize=(13, 4.5), width=0.85)
plt.axhline(limite, color="k", ls="--", lw=1); plt.axhline(-limite, color="k", ls="--", lw=1, label="±1.96/√N")
plt.title("Correlación de cada serie en el día k-i con el rendimiento de Peñoles en k+1")
plt.xlabel("Rezago de la variable de entrada"); plt.ylabel("Correlación"); plt.legend(ncol=4, fontsize=8)
plt.grid(alpha=0.3); plt.tight_layout(); plt.show()

print("Rezagos significativos por serie (|corr| > umbral):")
for col in cruzada.columns:
    sig = [i for i in rezagos if abs(cruzada[col].iloc[i]) > limite]
    print(f"  {col:12s}: {sig if sig else 'ninguno'}")
print(cruzada.round(3))


# ----------------------------------------------------------------------
# 4. Autocorrelación
# ----------------------------------------------------------------------
fig, axs = plt.subplots(1, 3, figsize=(17, 4))
plot_acf(rend["penoles"], lags=20, ax=axs[0], zero=False, title="ACF - rendimiento de Peñoles")
plot_pacf(rend["penoles"], lags=20, ax=axs[1], zero=False, method="ywm", title="PACF - rendimiento de Peñoles")
plot_acf(rend["penoles"] ** 2, lags=20, ax=axs[2], zero=False, title="ACF - rendimiento al cuadrado (volatilidad)")
for ax in axs:
    ax.grid(alpha=0.3)
plt.tight_layout(); plt.show()

acf_r, pacf_r = acf(rend["penoles"], nlags=20)[1:], pacf(rend["penoles"], nlags=20, method="ywm")[1:]
acf_r2 = acf(rend["penoles"] ** 2, nlags=20)[1:]
print("Rezagos significativos en la PACF de Peñoles:", [i + 1 for i, v in enumerate(pacf_r) if abs(v) > limite])
print("Rezagos significativos en la ACF de Peñoles: ", [i + 1 for i, v in enumerate(acf_r) if abs(v) > limite])
print("Rezagos significativos en la ACF de r²:      ", [i + 1 for i, v in enumerate(acf_r2) if abs(v) > limite])


# ----------------------------------------------------------------------
# 5. Número de rezagos
# ----------------------------------------------------------------------
filas_n = []
for n in range(1, 11):
    X, Y = dp.crear_ventanas(rend, n=n)
    partes = dp.particion_cronologica(X, Y)
    (Xtr, Ytr), (Xva, Yva) = partes["train"], partes["val"]
    esc = StandardScaler().fit(Xtr)
    modelo = LinearRegression().fit(esc.transform(Xtr), Ytr)
    pred = modelo.predict(esc.transform(Xva))
    rmse_h = np.sqrt(((Yva.to_numpy() - pred) ** 2).mean(axis=0))
    da = (np.sign(pred) == np.sign(Yva.to_numpy())).mean()
    filas_n.append({"n": n, "Entradas (6n)": 6 * n, "RMSE val. promedio": rmse_h.mean(),
                    "RMSE val. k+1": rmse_h[0], "Acierto direccional val.": da})
tabla_n = pd.DataFrame(filas_n).set_index("n")

# Referencia: predecir 0
_, Yva_ref = dp.particion_cronologica(*dp.crear_ventanas(rend, n=1))["val"]
rmse_cero = np.sqrt((Yva_ref.to_numpy() ** 2).mean())
print(f"RMSE de referencia (predecir rendimiento 0): {rmse_cero:.6f}")

fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(tabla_n.index, tabla_n["RMSE val. promedio"], "o-", label="Modelo lineal")
ax.axhline(rmse_cero, color="gray", ls="--", label="Predecir 0")
ax.axvline(dp.N_REZAGOS, color="r", ls=":", label=f"n elegido = {dp.N_REZAGOS}")
ax.set(xlabel="Número de rezagos n", ylabel="RMSE en validación", title="Error de validación según n")
ax.legend(); ax.grid(alpha=0.3); plt.show()
print(tabla_n.round(6))

print("RESUMEN DEL ANÁLISIS CUANTITATIVO")
no_est = tabla_adf.index[tabla_adf["¿Precio estacionario?"] == "No"].tolist()
si_est = tabla_adf.index[tabla_adf["¿Rendimiento estacionario?"] == "Sí"].tolist()
print(f"- Precios NO estacionarios (p > 0.05): {no_est}")
print(f"- Rendimientos estacionarios (p < 0.05): {si_est}")
print("- Correlación con Peñoles el mismo día: " +
      ", ".join(f"{k} {v:.2f}" for k, v in corr_penoles.items()))
mejor_n = tabla_n["RMSE val. promedio"].idxmin()
print(f"- Menor RMSE de validación con n = {mejor_n}; con n = {dp.N_REZAGOS}: "
      f"{tabla_n.loc[dp.N_REZAGOS, 'RMSE val. promedio']:.6f} "
      f"(diferencia {100 * (tabla_n.loc[dp.N_REZAGOS, 'RMSE val. promedio'] / tabla_n['RMSE val. promedio'].min() - 1):.2f} %)")


# ----------------------------------------------------------------------
# 6. Partición y escalamiento
# ----------------------------------------------------------------------
d = dp.preparar_datos()

resumen_datos = pd.DataFrame({
    "Ventanas": [len(d[f"fechas_{p}"]) for p in ["train", "val", "test"]],
    "Desde": [d[f"fechas_{p}"][0].date() for p in ["train", "val", "test"]],
    "Hasta": [d[f"fechas_{p}"][-1].date() for p in ["train", "val", "test"]],
    "Forma X": [d[f"X_{p}"].shape for p in ["train", "val", "test"]],
    "Forma Y": [d[f"Y_{p}"].shape for p in ["train", "val", "test"]]},
    index=["Entrenamiento", "Validación", "Prueba"])
print(resumen_datos)

fig, ax = plt.subplots(figsize=(12, 4.5))
precio_p = d["precios"]["penoles"]
for p, color, etiqueta in [("train", "tab:blue", "Entrenamiento"), ("val", "tab:orange", "Validación"), ("test", "tab:green", "Prueba")]:
    f = d[f"fechas_{p}"]
    ax.plot(precio_p.loc[f[0]:f[-1]], color=color, label=etiqueta)
ax.set(title="Partición cronológica sobre el precio de Peñoles", ylabel="Precio (MXN)")
ax.legend(); ax.grid(alpha=0.3); plt.show()

print("Comprobaciones:")
print(f"- Orden cronológico sin traslape: {d['fechas_train'][-1] < d['fechas_val'][0] < d['fechas_val'][-1] < d['fechas_test'][0]}")
print(f"- Entrenamiento escalado: media máx |{np.abs(d['X_train'].mean(axis=0)).max():.1e}|, "
      f"desviación entre {d['X_train'].std(axis=0).min():.3f} y {d['X_train'].std(axis=0).max():.3f}")
print(f"- Validación escalada con los parámetros del entrenamiento: "
      f"media val {d['X_val'].mean():.3f}, desv. val {d['X_val'].std():.3f}")
print(f"- Datos faltantes en X o Y: {sum(int(np.isnan(d[k]).sum()) for k in ['X_train','Y_train','X_val','Y_val','X_test','Y_test'])}")

X_train, Y_train = np.asarray(d["X_train"]), np.asarray(d["Y_train"])
X_val,   Y_val   = np.asarray(d["X_val"]),   np.asarray(d["Y_val"])
X_test,  Y_test  = np.asarray(d["X_test"]),  np.asarray(d["Y_test"])
esc_y = d["escalador_y"]

fechas_test = pd.DatetimeIndex(d["fechas_test"])
fechas_val  = pd.DatetimeIndex(d["fechas_val"])
HORIZONTES = [f"k+{i}" for i in range(1, 6)]

# Rendimientos sin escalar
Y_val_real  = esc_y.inverse_transform(Y_val)
Y_test_real = esc_y.inverse_transform(Y_test)

print(f"X_train {X_train.shape} | X_val {X_val.shape} | X_test {X_test.shape}")
print(f"Y_train {Y_train.shape} | Y_val {Y_val.shape} | Y_test {Y_test.shape}")
print(f"Prueba: {fechas_test[0].date()} a {fechas_test[-1].date()}")


# ----------------------------------------------------------------------
# 7. Métricas y referencia
# ----------------------------------------------------------------------
def metricas(Y_real, P_real):
    err = Y_real - P_real
    t = pd.DataFrame({
        "RMSE": np.sqrt((err ** 2).mean(axis=0)),
        "MAE": np.abs(err).mean(axis=0),
        "Acierto direccional": (np.sign(P_real) == np.sign(Y_real)).mean(axis=0),
    }, index=HORIZONTES)
    t.loc["promedio"] = t.mean()
    return t

def rmse_prom(Y, P):
    return np.sqrt(((Y - P) ** 2).mean(axis=0)).mean()

P_cero_test = np.zeros_like(Y_test_real)
P_cero_val  = np.zeros_like(Y_val_real)
met_cero = metricas(Y_test_real, P_cero_test)
met_cero["Acierto direccional"] = np.nan
print("Referencia 'predecir 0' en PRUEBA")
print(met_cero.round(6))


# ----------------------------------------------------------------------
# 8. ADALINE
# ----------------------------------------------------------------------
adaline_mco = LinearRegression().fit(X_train, Y_train)

P_val_mco  = adaline_mco.predict(X_val)
P_test_mco = adaline_mco.predict(X_test)
print(f"ADALINE (MCO) | RMSE escalado promedio -> train: {rmse_prom(Y_train, adaline_mco.predict(X_train)):.4f} | val: {rmse_prom(Y_val, P_val_mco):.4f}")

class Adaline:
    def __init__(self, lr=0.01, epocas=5000, paciencia=100, seed=0):
        self.lr, self.epocas, self.paciencia, self.seed = lr, epocas, paciencia, seed

    def fit(self, X, Y, Xv=None, Yv=None):
        rng = np.random.default_rng(self.seed)
        N, p = X.shape
        self.W = rng.normal(0, 0.01, size=(p, Y.shape[1]))
        self.b = np.zeros(Y.shape[1])
        self.hist = {"train": [], "val": []}
        mejor, mejor_W, mejor_b, sin_mejora = np.inf, self.W.copy(), self.b.copy(), 0
        for ep in range(self.epocas):
            E = X @ self.W + self.b - Y
            self.W -= self.lr * (X.T @ E) / N
            self.b -= self.lr * E.mean(axis=0)
            self.hist["train"].append(0.5 * np.mean(np.sum((X @ self.W + self.b - Y) ** 2, axis=1)))
            if Xv is not None:
                jv = 0.5 * np.mean(np.sum((self.predict(Xv) - Yv) ** 2, axis=1))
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
        return X @ self.W + self.b

# Tasa de aprendizaje
filas = []
for lr in [0.001, 0.005, 0.01, 0.05]:
    m = Adaline(lr=lr).fit(X_train, Y_train, X_val, Y_val)
    filas.append({"lr": lr, "épocas usadas": m.epocas_usadas, "mejor época": m.mejor_epoca,
                  "RMSE val.": rmse_prom(Y_val, m.predict(X_val))})
tabla_lr = pd.DataFrame(filas).set_index("lr")
print(tabla_lr.round(5))

lr_mejor = tabla_lr["RMSE val."].idxmin()
adaline_gd = Adaline(lr=lr_mejor).fit(X_train, Y_train, X_val, Y_val)
P_val_gd  = adaline_gd.predict(X_val)
P_test_gd = adaline_gd.predict(X_test)
print(f"\nADALINE (GD) con lr = {lr_mejor} | mejor época: {adaline_gd.mejor_epoca} | RMSE val.: {rmse_prom(Y_val, P_val_gd):.4f}")

fig, axs = plt.subplots(1, 2, figsize=(13, 4))
axs[0].plot(adaline_gd.hist["train"], label="Entrenamiento")
axs[0].plot(adaline_gd.hist["val"], label="Validación")
axs[0].axvline(adaline_gd.mejor_epoca - 1, color="r", ls=":", label="Mejor época")
axs[0].set(title="ADALINE: curva de aprendizaje", xlabel="Época", ylabel="J (error cuadrático)")
axs[0].set_xscale("log"); axs[0].legend(); axs[0].grid(alpha=0.3)

# Comparación GD vs. MCO
dif_pesos = np.abs(adaline_gd.W - adaline_mco.coef_.T).max()
dif_pred = np.abs(P_test_gd - P_test_mco).max()
axs[1].scatter(P_test_mco.ravel(), P_test_gd.ravel(), s=6, alpha=0.4)
lim = [min(P_test_mco.min(), P_test_gd.min()), max(P_test_mco.max(), P_test_gd.max())]
axs[1].plot(lim, lim, "r--", lw=1)
axs[1].set(title="Predicciones de prueba: GD vs. MCO (escalado)", xlabel="MCO", ylabel="GD"); axs[1].grid(alpha=0.3)
plt.tight_layout(); plt.show()
print(f"Diferencia máxima de pesos GD vs. MCO: {dif_pesos:.4f} | de predicciones en prueba: {dif_pred:.4f}")


# ----------------------------------------------------------------------
# 9. MLP 1
# ----------------------------------------------------------------------
def entrenar_mlp(oculta, alpha, activacion="tanh", lr=1e-3, seed=0, max_epocas=300, paciencia=25):
    mlp = MLPRegressor(hidden_layer_sizes=oculta, activation=activacion, solver="adam",
                       alpha=alpha, learning_rate_init=lr, batch_size=32, random_state=seed)
    mejor, mejor_mlp, sin_mejora = np.inf, None, 0
    hist = {"train": [], "val": []}
    for ep in range(max_epocas):
        mlp.partial_fit(X_train, Y_train)
        ltr = np.mean((mlp.predict(X_train) - Y_train) ** 2)
        lva = np.mean((mlp.predict(X_val) - Y_val) ** 2)
        hist["train"].append(ltr); hist["val"].append(lva)
        if lva < mejor - 1e-7:
            mejor, mejor_mlp, sin_mejora = lva, copy.deepcopy(mlp), 0
        else:
            sin_mejora += 1
            if sin_mejora >= paciencia:
                break
    mejor_mlp.hist = hist
    mejor_mlp.mejor_epoca = int(np.argmin(hist["val"])) + 1
    return mejor_mlp

# Búsqueda de neuronas y alpha con validación
oculta_opciones = [(4,), (8,), (16,)]
alpha_opciones = [1e-3, 1e-2, 1e-1, 1.0]
semillas = [0, 1, 2]

resultados, modelos = [], {}
for oc in oculta_opciones:
    for al in alpha_opciones:
        ms = [entrenar_mlp(oc, al, seed=s) for s in semillas]
        rv = [rmse_prom(Y_val, m.predict(X_val)) for m in ms]
        modelos[(oc, al)] = ms[int(np.argmin(rv))]
        resultados.append({"Neuronas ocultas": oc[0], "alpha": al,
                           "RMSE val. (media 3 semillas)": np.mean(rv), "Desv.": np.std(rv),
                           "Mejor época (mejor semilla)": modelos[(oc, al)].mejor_epoca})
tabla_mlp = pd.DataFrame(resultados)
print(tabla_mlp.round(5))

mejor_fila = tabla_mlp.loc[tabla_mlp["RMSE val. (media 3 semillas)"].idxmin()]
oc_mejor, al_mejor = (int(mejor_fila["Neuronas ocultas"]),), mejor_fila["alpha"]
mlp1 = modelos[(oc_mejor, al_mejor)]
print(f"MLP 1 elegida -> capa oculta {oc_mejor}, alpha = {al_mejor}, activación tanh, mejor época = {mlp1.mejor_epoca}")

P_val_mlp  = mlp1.predict(X_val)
P_test_mlp = mlp1.predict(X_test)
print(f"RMSE escalado promedio -> train: {rmse_prom(Y_train, mlp1.predict(X_train)):.4f} | val: {rmse_prom(Y_val, P_val_mlp):.4f}")

fig, axs = plt.subplots(1, 2, figsize=(13, 4))
piv = tabla_mlp.pivot(index="Neuronas ocultas", columns="alpha", values="RMSE val. (media 3 semillas)")
im = axs[0].imshow(piv.values, cmap="viridis_r", aspect="auto")
axs[0].set_xticks(range(len(piv.columns)), [str(a) for a in piv.columns]); axs[0].set_yticks(range(len(piv.index)), piv.index)
for i in range(piv.shape[0]):
    for j in range(piv.shape[1]):
        axs[0].text(j, i, f"{piv.values[i, j]:.4f}", ha="center", va="center", color="w", fontsize=8)
axs[0].set(title="RMSE de validación por configuración", xlabel="alpha", ylabel="Neuronas ocultas"); plt.colorbar(im, ax=axs[0])

axs[1].plot(mlp1.hist["train"], label="Entrenamiento"); axs[1].plot(mlp1.hist["val"], label="Validación")
axs[1].axvline(mlp1.mejor_epoca - 1, color="r", ls=":", label="Early stopping (mejor época)")
axs[1].set(title="MLP 1: curva de aprendizaje (MSE escalado)", xlabel="Época"); axs[1].legend(); axs[1].grid(alpha=0.3)
plt.tight_layout(); plt.show()


# ----------------------------------------------------------------------
# 10. Evaluación de ADALINE y MLP 1
# ----------------------------------------------------------------------
P_test_real = {
    "ADALINE (MCO)": esc_y.inverse_transform(P_test_mco),
    "ADALINE (GD)":  esc_y.inverse_transform(P_test_gd),
    "MLP 1":         esc_y.inverse_transform(P_test_mlp),
}
P_val_real = {
    "ADALINE (MCO)": esc_y.inverse_transform(P_val_mco),
    "ADALINE (GD)":  esc_y.inverse_transform(P_val_gd),
    "MLP 1":         esc_y.inverse_transform(P_val_mlp),
}

met = {"Referencia (predecir 0)": met_cero}
met.update({k: metricas(Y_test_real, v) for k, v in P_test_real.items()})

resumen_test = pd.DataFrame({k: v.loc["promedio"] for k, v in met.items()}).T
print("Resumen en PRUEBA (promedio de los 5 horizontes)")
print(resumen_test.round(6))

print("RMSE por horizonte (prueba)")
rmse_h = pd.DataFrame({k: v["RMSE"].drop("promedio") for k, v in met.items()})
print(rmse_h.round(6))
print("Acierto direccional por horizonte (prueba)")
da_h = pd.DataFrame({k: v["Acierto direccional"].drop("promedio") for k, v in met.items()})
print(da_h.round(3))

fig, axs = plt.subplots(1, 3, figsize=(17, 4.3))

rmse_h.plot(kind="bar", ax=axs[0], width=0.85); axs[0].set(title="RMSE por horizonte (prueba)", ylabel="RMSE"); axs[0].tick_params(axis="x", rotation=0)
da_h.plot(kind="bar", ax=axs[1], width=0.85, legend=False); axs[1].axhline(0.5, color="k", ls="--", lw=1)
axs[1].set(title="Acierto direccional (prueba)", ylim=(0.4, 0.65)); axs[1].tick_params(axis="x", rotation=0)

n_ult = 100
axs[2].plot(fechas_test[-n_ult:], Y_test_real[-n_ult:, 0], "k", lw=1, label="Real")
axs[2].plot(fechas_test[-n_ult:], P_test_real["ADALINE (GD)"][-n_ult:, 0], lw=1, label="ADALINE (GD)")
axs[2].plot(fechas_test[-n_ult:], P_test_real["MLP 1"][-n_ult:, 0], lw=1, label="MLP 1")
axs[2].set(title=f"Rendimiento k+1: últimos {n_ult} días de prueba"); axs[2].legend(fontsize=8); axs[2].tick_params(axis="x", rotation=30)
for a in axs: a.grid(alpha=0.3)
plt.tight_layout(); plt.show()

ref = resumen_test.loc["Referencia (predecir 0)", "RMSE"]
print("LECTURA DE RESULTADOS EN PRUEBA")
for nombre in ["ADALINE (MCO)", "ADALINE (GD)", "MLP 1"]:
    r, da = resumen_test.loc[nombre, "RMSE"], resumen_test.loc[nombre, "Acierto direccional"]
    cambio = 100 * (r / ref - 1)
    veredicto = "mejora" if cambio < 0 else "empeora"
    print(f"- {nombre}: RMSE {r:.6f} ({veredicto} {abs(cambio):.2f} % frente a predecir 0), acierto direccional {da:.3f}")
mejor = resumen_test.drop("Referencia (predecir 0)")["RMSE"].idxmin()
print(f"- Menor RMSE promedio en prueba entre los modelos: {mejor}")
sobre_ajuste = rmse_prom(Y_val, P_val_mlp) / rmse_prom(Y_train, mlp1.predict(X_train))
print(f"- Cociente RMSE val./train de la MLP 1: {sobre_ajuste:.2f} (cercano a 1 = poco sobreajuste)")


# ----------------------------------------------------------------------
# 11. MLP 2
# ----------------------------------------------------------------------
BUSCAR = True    # False: usa directo OCULTA_2 y ALPHA_2
OCULTA_2 = (50, 25, 10)
ALPHA_2 = 1.0
ACTIVACION_2 = "relu"
SEMILLAS = [0, 1, 2]
CRITERIO = "RMSE"

carpeta_img, carpeta_modelos, carpeta_res = Path("img"), Path("modelos"), Path("resultados")
for c in (carpeta_img, carpeta_modelos, carpeta_res):
    c.mkdir(exist_ok=True)

datos_ent = (X_train, Y_train, X_val, Y_val)

def mejor_de_semillas(oculta, alpha, activacion):
    redes = [mm.entrenar_mlp(*datos_ent, oculta, alpha, activacion, seed=s) for s in SEMILLAS]
    rmse_val = [rmse_prom(Y_val, r.predict(X_val)) for r in redes]
    return redes[int(np.argmin(rmse_val))], rmse_val

adaline = mm.Adaline(lr=0.01).fit(*datos_ent)
mlp1, _ = mejor_de_semillas((4,), 1.0, "tanh")
print(f"ADALINE | RMSE val. (normalizado): {rmse_prom(Y_val, adaline.predict(X_val)):.4f}")
print(f"MLP 1   | RMSE val. (normalizado): {rmse_prom(Y_val, mlp1.predict(X_val)):.4f}")

if BUSCAR:
    filas = []
    for oculta in [(20, 10), (10, 10, 10), (50, 25, 10)]:
        for alpha in [0.01, 0.1, 1.0]:
            red, rmse_val = mejor_de_semillas(oculta, alpha, ACTIVACION_2)
            filas.append({"oculta": oculta, "alpha": alpha, "pesos": contar_pesos(red),
                          "RMSE val. (media)": np.mean(rmse_val), "desv.": np.std(rmse_val)})
    tabla_busqueda = pd.DataFrame(filas).sort_values("RMSE val. (media)").reset_index(drop=True)
    tabla_busqueda.to_csv(carpeta_res / "mlp2_busqueda.csv", index=False)
    print(tabla_busqueda.round(5))
    OCULTA_2, ALPHA_2 = tabla_busqueda.loc[0, "oculta"], float(tabla_busqueda.loc[0, "alpha"])

mlp2, _ = mejor_de_semillas(OCULTA_2, ALPHA_2, ACTIVACION_2)
print(f"MLP 2 elegida: capas ocultas {OCULTA_2}, {ACTIVACION_2}, alpha = {ALPHA_2}, mejor época = {mlp2.mejor_epoca}")
print(f"MLP 2   | RMSE val. (normalizado): {rmse_prom(Y_val, mlp2.predict(X_val)):.4f}")

modelos = {"ADALINE": adaline, "MLP 1": mlp1, "MLP 2": mlp2}
colores = {"ADALINE": "tab:blue", "MLP 1": "tab:orange", "MLP 2": "tab:green", "Predecir 0": "gray", "Siempre sube": "gray"}
print("Número de pesos:", {nombre: contar_pesos(m) for nombre, m in modelos.items()})


# ----------------------------------------------------------------------
# 12. Sobreajuste
# ----------------------------------------------------------------------
# Misma red sin alpha ni early stopping
libre = mm.entrenar_mlp(*datos_ent, OCULTA_2, 0.0, ACTIVACION_2, max_epocas=100, paciencia=100)

fig, axs = plt.subplots(1, 2, figsize=(13, 4))
for ax, red, titulo in [(axs[0], libre, "MLP 2 SIN regularización ni early stopping"),
                        (axs[1], mlp2, f"MLP 2 final (alpha = {ALPHA_2}, early stopping)")]:
    ax.plot(red.hist["train"], "b-", label="Entrenamiento")
    ax.plot(red.hist["val"], "r-", label="Validación")
    ax.axvline(red.mejor_epoca - 1, color="k", ls="--", lw=1, label=f"Mejor época ({red.mejor_epoca})")
    ax.set(title=titulo, xlabel="Época", ylabel="Costo (MSE normalizado)")
    ax.legend(); ax.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(carpeta_img / "p3_sobreajuste_mlp2.png", dpi=120); plt.show()
print(f"Sin regularizar, época 100 -> MSE entrenamiento: {libre.hist['train'][-1]:.3f} | validación: {libre.hist['val'][-1]:.3f}")

# RMSE relativo = RMSE del modelo / RMSE de predecir 0
def a_rendimientos(Y_norm):
    return esc_y.inverse_transform(Y_norm)

filas = {}
for nombre, modelo in modelos.items():
    filas[nombre] = {}
    for etiqueta, X, Y in [("Entrenamiento", X_train, Y_train), ("Validación", X_val, Y_val), ("Prueba", X_test, Y_test)]:
        Yr, Pr = a_rendimientos(Y), a_rendimientos(modelo.predict(X))
        filas[nombre][etiqueta] = rmse_prom(Yr, Pr) / rmse_prom(Yr, 0)
tabla_gen = pd.DataFrame(filas).T
tabla_gen["Pesos"] = [contar_pesos(m) for m in modelos.values()]
tabla_gen.to_csv(carpeta_res / "generalizacion.csv")
print("RMSE relativo a predecir 0 (promedio de los 5 horizontes)")
print(tabla_gen.round(4))


# ----------------------------------------------------------------------
# 13. Comparación de los 3 modelos
# ----------------------------------------------------------------------
Y_real = a_rendimientos(Y_test)
pred = {nombre: a_rendimientos(m.predict(X_test)) for nombre, m in modelos.items()}
met = {nombre: metricas(Y_real, P) for nombre, P in pred.items()}

# Referencias
met["Predecir 0"] = metricas(Y_real, np.zeros_like(Y_real))
met["Predecir 0"]["Acierto direccional"] = np.nan
siempre_sube = (Y_real > 0).mean(axis=0)

tablas = {}
for metrica in ["RMSE", "MAE", "Acierto direccional"]:
    tablas[metrica] = pd.DataFrame({nombre: m[metrica] for nombre, m in met.items()})
tablas["Acierto direccional"] = tablas["Acierto direccional"].drop(columns="Predecir 0")
tablas["Acierto direccional"]["Siempre sube"] = np.append(siempre_sube, siempre_sube.mean())

for metrica, tabla in tablas.items():
    print(f"\n{metrica} en prueba")
    print(tabla.round(6 if metrica != "Acierto direccional" else 3))
    tabla.to_csv(carpeta_res / f"prueba_{metrica.lower().replace(' ', '_')}.csv")

fig, axs = plt.subplots(1, 3, figsize=(17, 4.5))
for ax, (metrica, tabla) in zip(axs, tablas.items()):
    for nombre in tabla.columns:
        ref = nombre not in modelos
        ax.plot(HORIZONTES, tabla.loc[HORIZONTES, nombre], "--" if ref else "o-", color=colores[nombre], label=nombre)
    ax.set(title=f"{metrica} por horizonte (prueba)", xlabel="Horizonte", ylabel=metrica)
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
axs[2].axhline(0.5, color="k", ls=":", lw=1)
plt.tight_layout(); plt.savefig(carpeta_img / "p3_metricas_horizonte.png", dpi=120); plt.show()

n_ult = 100
fechas = d["fechas_test"][-n_ult:]
fig, axs = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
for ax, h in zip(axs, [0, 4]):
    ax.plot(fechas, Y_real[-n_ult:, h], color="k", lw=0.9, alpha=0.6, label="Real")
    for nombre, P in pred.items():
        ax.plot(fechas, P[-n_ult:, h], color=colores[nombre], lw=1.5, label=nombre)
    ax.set(title=f"Rendimiento en {HORIZONTES[h]}: real contra predicho (últimos {n_ult} días de prueba)", ylabel="Rendimiento log.")
    ax.legend(ncol=4, fontsize=8); ax.grid(alpha=0.3)
axs[1].set_xlabel("Día k en que se hace la predicción")
plt.tight_layout(); plt.savefig(carpeta_img / "p3_real_vs_predicho.png", dpi=120); plt.show()


# ----------------------------------------------------------------------
# 14. Mejor modelo
# ----------------------------------------------------------------------
resumen = pd.DataFrame({nombre: m.loc["promedio"] for nombre, m in met.items()}).T
resumen["Mejora vs. predecir 0 (%)"] = 100 * (1 - resumen["RMSE"] / resumen.loc["Predecir 0", "RMSE"])
resumen.to_csv(carpeta_res / "resumen_prueba.csv")
print("Resumen en prueba (promedio de k+1 a k+5)")
print(resumen.round(6))

candidatos = resumen.loc[list(modelos), CRITERIO]
mejor = candidatos.idxmax() if CRITERIO == "Acierto direccional" else candidatos.idxmin()
print(f"MEJOR MODELO (criterio: {CRITERIO} promedio en prueba): {mejor}")

for nombre, modelo in modelos.items():
    joblib.dump(modelo, carpeta_modelos / f"{nombre.lower().replace(' ', '')}.joblib")
joblib.dump({"nombre": mejor, "modelo": modelos[mejor], "escalador_x": d["escalador_x"],
             "escalador_y": esc_y, "n": d["n"], "h": d["h"]}, carpeta_modelos / "mejor_modelo.joblib")

predicciones = pd.DataFrame(Y_real, index=d["fechas_test"], columns=[f"real_{h}" for h in HORIZONTES])
for nombre, P in pred.items():
    for j, h in enumerate(HORIZONTES):
        predicciones[f"{nombre.lower().replace(' ', '')}_{h}"] = P[:, j]
predicciones.to_csv(carpeta_res / "predicciones_prueba.csv")
print("Modelos guardados en modelos/ y tablas en resultados/")


# ----------------------------------------------------------------------
# 15. Simulación en tiempo real
# ----------------------------------------------------------------------
MODELO_SIM = "mejor"    # "mejor", "ADALINE", "MLP 1" o "MLP 2"
FECHA_INICIO = None
N_PASOS = 40
PAUSA = 0.05
HORIZONTE_GRAFICA = 1

d_sim = dp.preparar_datos()
sim = crear_simulador(modelo=MODELO_SIM, fecha_inicio=FECHA_INICIO, n_pasos=N_PASOS, d=d_sim)
print(f"Modelo: {sim.nombre} | ventana n = {sim.n} | {len(sim.fechas_sim)} días a simular "
      f"({sim.fechas_sim[0].date()} a {sim.fechas_sim[-1].date()})")
print(f"Bloque de prueba completo: {len(d_sim['fechas_test'])} días "
      f"({d_sim['fechas_test'][0].date()} a {d_sim['fechas_test'][-1].date()})")

for _ in range(3):
    info = sim.paso()
    print(sim.texto(info, "completo"))

x_hoy = sim.construir_ventana(info["pos"])
print(f"\nVentana del último día (1 fila x {x_hoy.shape[1]} entradas), primeras columnas:")
print(x_hoy.iloc[:, :8].round(4))
print(f"¿La ventana armada en vivo es idéntica a la de data_prep.crear_ventanas? {sim.ventana_ok}")
sim.reiniciar()

fig_sim = sim.ejecutar(pausa=PAUSA, graficar=True, consola="compacto", ventana=40,
                       h_graf=HORIZONTE_GRAFICA, guardar=True)


# ----------------------------------------------------------------------
# 16. Simulación del bloque de prueba completo
# ----------------------------------------------------------------------
sim_todo = crear_simulador(modelo=MODELO_SIM, n_pasos=None, d=d_sim)
while not sim_todo.terminado:
    sim_todo.paso()
sim_todo.cerrar()
res_sim = sim_todo.resumen()
print(f"Simulación completa: {len(sim_todo.pasos)} días | modelo {sim_todo.nombre}")
print(res_sim.round(6))

# Comparación con la evaluación de la Parte I
Y_lote = sim_todo.esc_y.inverse_transform(np.asarray(d_sim["Y_test"]))
P_lote = sim_todo.esc_y.inverse_transform(sim_todo.modelo.predict(np.asarray(d_sim["X_test"])))
comp = pd.DataFrame({
    "RMSE lote (Parte I)": np.sqrt(((Y_lote - P_lote) ** 2).mean(axis=0)),
    "RMSE simulación": res_sim.loc[HORIZONTES, "RMSE"].to_numpy(),
    "Acierto lote (Parte I)": (np.sign(P_lote) == np.sign(Y_lote)).mean(axis=0),
    "Acierto simulación": res_sim.loc[HORIZONTES, "Acierto direccional"].to_numpy()}, index=HORIZONTES)
print(comp.round(6))
iguales = np.allclose(comp.iloc[:, 0], comp.iloc[:, 1]) and np.allclose(comp.iloc[:, 2], comp.iloc[:, 3])
print(f"¿La simulación reproduce las métricas de la Parte I? {'Sí' if iguales else 'NO, revisar'}")
print(f"¿Todas las ventanas en vivo coinciden con data_prep? {sim_todo.ventana_ok}")
res_sim.to_csv(carpeta_res / "simulacion_resumen_bloque_completo.csv")

ev = pd.DataFrame(sim_todo.eventos)
he = pd.DataFrame(sim_todo.hist_err).dropna(subset=["rmse"])

fig, axs = plt.subplots(3, 1, figsize=(13, 11))
for h, color in [("k+1", "tab:orange"), ("k+5", "tab:red")]:
    e = ev[ev["horizonte"] == h]
    axs[0].plot(e["fecha_objetivo"], e["P_hat"], color=color, lw=1, label=f"Estimado ({h}, hecho {h[-1]} día(s) antes)")
e1 = ev[ev["horizonte"] == "k+1"]
axs[0].plot(e1["fecha_objetivo"], e1["P_real"], "k", lw=1.3, label="Precio real")
axs[0].set(title="Precio de Peñoles: real contra estimado en todo el bloque de prueba", ylabel="MXN")
axs[0].legend(fontsize=8)

axs[1].plot(he["fecha"], he["rmse"], color="tab:red", label=sim_todo.nombre)
axs[1].plot(he["fecha"], he["rmse0"], "--", color="gray", label="Predecir 0")
axs[1].set(title="RMSE acumulado (promedio k+1..k+5) a lo largo de la simulación", ylabel="RMSE")
axs[1].legend(fontsize=8)

mape = res_sim.loc[HORIZONTES, "Error % en precio (MAPE)"]
axs[2].bar(HORIZONTES, mape, color="tab:blue")
for i, v in enumerate(mape):
    axs[2].text(i, v, f"{v:.2f}%", ha="center", va="bottom", fontsize=9)
axs[2].set(title="Error medio en precio según el horizonte", ylabel="%")
for a in axs:
    a.grid(alpha=0.3)
plt.tight_layout(); plt.savefig(carpeta_img / "simulacion_bloque_completo.png", dpi=120)

p = res_sim.loc["promedio"]
mejor_h = res_sim.loc[HORIZONTES, "Mejora vs. predecir 0 (%)"].idxmax()
print("LECTURA DE LA SIMULACIÓN EN TIEMPO REAL")
print(f"- Modelo: {sim_todo.nombre}, {len(sim_todo.pasos)} días simulados.")
print(f"- RMSE promedio {p['RMSE']:.6f} contra {p['RMSE predecir 0']:.6f} de predecir 0 "
      f"({p['Mejora vs. predecir 0 (%)']:+.2f} %).")
print(f"- Acierto direccional promedio: {100 * p['Acierto direccional']:.1f} %.")
print(f"- Error medio en precio: de {res_sim.loc['k+1', 'Error % en precio (MAPE)']:.2f} % en k+1 "
      f"a {res_sim.loc['k+5', 'Error % en precio (MAPE)']:.2f} % en k+5 (crece porque el error de precio se acumula).")
print(f"- Horizonte con mayor mejora frente a predecir 0: {mejor_h}.")

plt.ioff()
plt.show()
