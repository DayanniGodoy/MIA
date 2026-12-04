"""
=============================================================================
PROYECTO 3 - REDES NEURONALES MULTICAPA (PEÑOLES)
mlp2_evaluacion.py: MLP 2, sobreajuste, comparación en prueba y elección del
mejor modelo (Parte I, puntos 3 y 4 — Persona 3)
=============================================================================
Mismo código que la sección "MLP 2 y evaluación comparativa" del notebook.
Al final guarda en modelos/:
    adaline.joblib, mlp1.joblib, mlp2.joblib
    mejor_modelo.joblib  -> {"nombre", "modelo", "escalador_x", "escalador_y", "n", "h"}
que es lo que usa la simulación en tiempo real (simulacion.py).

Uso:  python mlp2_evaluacion.py      (o desde main.py --reentrenar)
"""

import warnings
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_prep import preparar_datos
from modelos_mlp import HORIZONTES, Adaline, contar_pesos, entrenar_mlp, metricas, rmse_prom

try:
    from IPython.display import display
except ImportError:
    display = print
warnings.filterwarnings("ignore")
pd.set_option("display.width", 200, "display.max_columns", 20)

# ---------------- Parámetros que se pueden cambiar en la demo ----------------
BUSCAR = True                       # False: no hace la búsqueda y usa directo OCULTA_2 y ALPHA_2
OCULTA_2 = (50, 25, 10)             # neuronas por capa oculta de la MLP 2
ALPHA_2 = 1.0                       # regularización L2 de la MLP 2
ACTIVACION_2 = "relu"               # 'relu', 'tanh', 'logistic', 'identity'
SEMILLAS = [0, 1, 2]                # se entrena con cada una y se queda la mejor en validación
CRITERIO = "RMSE"                   # métrica con la que se elige el mejor: 'RMSE', 'MAE' o 'Acierto direccional'

carpeta_img, carpeta_modelos, carpeta_res = Path("img"), Path("modelos"), Path("resultados")
for c in (carpeta_img, carpeta_modelos, carpeta_res):
    c.mkdir(exist_ok=True)


# ===========================================================================
# #### 1. Datos comunes
#
# Los 3 modelos usan las mismas entradas (5 rezagos de 6 series = 30 variables), las mismas 5 salidas y la misma partición. La predicción es **directa**: una sola red con 5 neuronas de salida.
# ===========================================================================

d = preparar_datos()
X_train, Y_train = d["X_train"], d["Y_train"]
X_val, Y_val = d["X_val"], d["Y_val"]
X_test, Y_test = d["X_test"], d["Y_test"]
esc_y = d["escalador_y"]
datos_ent = (X_train, Y_train, X_val, Y_val)

print(f"Entrenamiento {X_train.shape} | Validación {X_val.shape} | Prueba {X_test.shape} | Salidas: {Y_train.shape[1]}")


# ===========================================================================
# #### 2. ADALINE y MLP 1
#
# Se entrenan con la misma configuración y semillas de la sección anterior: ADALINE con gradiente descendente ($\eta = 0.01$) y MLP 1 con una capa de 4 neuronas, `tanh` y `alpha = 1`.
# ===========================================================================

def mejor_de_semillas(oculta, alpha, activacion):
    """Entrena una red por semilla. Regresa la mejor en validación y los RMSE de todas."""
    redes = [entrenar_mlp(*datos_ent, oculta, alpha, activacion, seed=s) for s in SEMILLAS]
    rmse_val = [rmse_prom(Y_val, r.predict(X_val)) for r in redes]
    return redes[int(np.argmin(rmse_val))], rmse_val

adaline = Adaline(lr=0.01).fit(*datos_ent)
mlp1, _ = mejor_de_semillas((4,), 1.0, "tanh")
print(f"ADALINE | RMSE val. (normalizado): {rmse_prom(Y_val, adaline.predict(X_val)):.4f}")
print(f"MLP 1   | RMSE val. (normalizado): {rmse_prom(Y_val, mlp1.predict(X_val)):.4f}")


# ===========================================================================
# #### 3. Diseño de la MLP 2
#
# | | MLP 1 | MLP 2 |
# |---|---|---|
# | Capas ocultas | 1 | 2 o 3 (según la búsqueda) |
# | Neuronas | 4 | de 30 a 85 en total |
# | Activación | `tanh` (se satura entre −1 y 1) | `relu` (no se satura con valores positivos) |
# | Optimizador | Adam | Adam |
# | Contra el sobreajuste | `alpha` + early stopping cronológico | `alpha` + early stopping cronológico |
#
# La idea es que la MLP 2 tenga **mucha más capacidad**, para ver si en los datos hay relaciones no lineales que la red pequeña no alcance a aprender. Se prueban arquitecturas que ya usamos en la Tarea 8, como `(10, 10, 10)` y `(50, 25, 10)`, con 3 valores de `alpha` y 3 semillas. Se elige la de menor RMSE promedio en **validación**.
# ===========================================================================

if BUSCAR:
    filas = []
    for oculta in [(20, 10), (10, 10, 10), (50, 25, 10)]:
        for alpha in [0.01, 0.1, 1.0]:
            red, rmse_val = mejor_de_semillas(oculta, alpha, ACTIVACION_2)
            filas.append({"oculta": oculta, "alpha": alpha, "pesos": contar_pesos(red),
                          "RMSE val. (media)": np.mean(rmse_val), "desv.": np.std(rmse_val)})
    tabla_busqueda = pd.DataFrame(filas).sort_values("RMSE val. (media)").reset_index(drop=True)
    tabla_busqueda.to_csv(carpeta_res / "mlp2_busqueda.csv", index=False)
    display(tabla_busqueda.round(5))
    OCULTA_2, ALPHA_2 = tabla_busqueda.loc[0, "oculta"], float(tabla_busqueda.loc[0, "alpha"])

mlp2, _ = mejor_de_semillas(OCULTA_2, ALPHA_2, ACTIVACION_2)
print(f"MLP 2 elegida: capas ocultas {OCULTA_2}, {ACTIVACION_2}, alpha = {ALPHA_2}, mejor época = {mlp2.mejor_epoca}")
print(f"MLP 2   | RMSE val. (normalizado): {rmse_prom(Y_val, mlp2.predict(X_val)):.4f}")

modelos = {"ADALINE": adaline, "MLP 1": mlp1, "MLP 2": mlp2}
colores = {"ADALINE": "tab:blue", "MLP 1": "tab:orange", "MLP 2": "tab:green", "Predecir 0": "gray", "Siempre sube": "gray"}
print("Número de pesos:", {nombre: contar_pesos(m) for nombre, m in modelos.items()})


# ===========================================================================
# **Lectura.** En las 3 arquitecturas, el error de validación más bajo se obtiene con `alpha = 1`, la regularización más fuerte de la búsqueda. La elegida es `(50, 25, 10)`, con 3,140 pesos (unas 21 veces los de la MLP 1). Su ventaja sobre `(10, 10, 10)` es menor que la variación entre semillas, así que las dos son prácticamente equivalentes.
#
# #### 4. Sobreajuste y generalización
#
# Para ver qué aporta la regularización, se entrena la misma arquitectura **sin `alpha` y sin early stopping** y se compara con la MLP 2 final.
# ===========================================================================

# Sin alpha y sin early stopping: se deja entrenar 100 épocas completas
libre = entrenar_mlp(*datos_ent, OCULTA_2, 0.0, ACTIVACION_2, max_epocas=100, paciencia=100)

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

# RMSE relativo = RMSE del modelo / RMSE de predecir 0 (menor que 1: le gana a la referencia).
# Se usa relativo porque la volatilidad de Peñoles no es igual en los 3 periodos.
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
display(tabla_gen.round(4))


# ===========================================================================
# **Lectura**
# - **Sin regularización** la red memoriza: el error de entrenamiento baja hasta 0.65, mientras el de validación llega a su mínimo en la época 6 y luego sube hasta 1.30. Es sobreajuste.
# - **Con `alpha = 1` y early stopping** las dos curvas se estabilizan y quedan cerca, aunque la red tiene más pesos que datos de entrenamiento (3,140 contra 2,083 ventanas).
# - **Generalización:** la MLP 2 es la que mejor ajusta el entrenamiento (0.988), pero en prueba esa ventaja casi desaparece (0.999). Buena parte de lo que aprende de más es ruido del periodo de entrenamiento.
#
# #### 5. Evaluación comparativa en prueba
#
# Las métricas se calculan en **rendimientos reales** (sin normalizar), con $e = y - \hat{y}$:
#
# $$\text{RMSE}_h = \sqrt{\tfrac{1}{m}\sum e_h^2}, \qquad \text{MAE}_h = \tfrac{1}{m}\sum |e_h|, \qquad \text{DA}_h = \tfrac{1}{m}\sum \mathbb{1}\big[\text{signo}(\hat{y}_h) = \text{signo}(y_h)\big]$$
#
# Se agregan dos referencias: **predecir 0** para el error y decir **siempre "sube"** para la dirección. La segunda importa porque en el periodo de prueba Peñoles subió el 54 % de los días, así que un 50 % no es la vara correcta.
# ===========================================================================

Y_real = a_rendimientos(Y_test)
pred = {nombre: a_rendimientos(m.predict(X_test)) for nombre, m in modelos.items()}
met = {nombre: metricas(Y_real, P) for nombre, P in pred.items()}

# Referencias: predecir 0 para el error, y decir siempre "sube" para la dirección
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
    display(tabla.round(6 if metrica != "Acierto direccional" else 3))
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

n_ult = 100                                                    # últimos días de prueba que se grafican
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


# ===========================================================================
# **Lectura**
# - **Evolución del error:** el RMSE crece muy poco de $k+1$ a $k+5$ (alrededor de 1 % a 2 %). Es lo esperado, porque se predice el rendimiento de **cada día** y no el acumulado, y la predicción directa no arrastra el error de un paso al siguiente.
# - **ADALINE** tiene el RMSE promedio más alto y no le gana a predecir 0.
# - **MLP 1** obtiene el menor RMSE promedio, gracias sobre todo a $k+1$ (0.03286).
# - **MLP 2** es más pareja: tiene el menor RMSE en $k+4$ y $k+5$, el menor MAE promedio de los 3 modelos y el mejor acierto direccional (52.5 %).
# - **Cuidado con el acierto direccional:** ningún modelo supera en promedio a decir siempre "sube" (54.1 %). En $k+5$ la MLP 2 predice casi una constante positiva, por eso su acierto ahí es igual al de esa referencia.
# - **Predicciones pequeñas:** los modelos predicen movimientos unas 10 veces menores que los reales y no anticipan las caídas ni subidas fuertes.
#
# #### 6. Elección del mejor modelo
# ===========================================================================

resumen = pd.DataFrame({nombre: m.loc["promedio"] for nombre, m in met.items()}).T
resumen["Mejora vs. predecir 0 (%)"] = 100 * (1 - resumen["RMSE"] / resumen.loc["Predecir 0", "RMSE"])
resumen.to_csv(carpeta_res / "resumen_prueba.csv")
print("Resumen en prueba (promedio de k+1 a k+5)")
display(resumen.round(6))

candidatos = resumen.loc[list(modelos), CRITERIO]              # promedio de k+1 a k+5 en prueba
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

print("Listo: modelos en modelos/, tablas en resultados/ y gráficas en img/")
