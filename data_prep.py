"""
=============================================================================
PROYECTO 3 - REDES NEURONALES MULTICAPA (PEÑOLES)
data_prep.py: datos, preprocesamiento y partición (Persona 1)
=============================================================================
Todos los integrantes importan este módulo para usar EXACTAMENTE las mismas
entradas (X) y salidas (Y):

    from data_prep import preparar_datos
    d = preparar_datos()
    d["X_train"], d["Y_train"], d["X_val"], d["Y_val"], d["X_test"], d["Y_test"]

Modelo:  (y_{k+1}, ..., y_{k+5}) = F(y_k, ..., y_{k-n+1}, x_k, ..., x_{k-n+1})
    y = rendimiento logarítmico diario de PE&OLES.MX
    x = rendimientos logarítmicos diarios de GLD, SLV, MXN=X, GDX y ^MXX

Pasos:
1. Descarga los precios de cierre diarios con yfinance (solo la primera vez)
   y los guarda en datos/precios_crudos.csv. Las siguientes veces lee ese
   CSV, así que todo el equipo trabaja con los mismos datos.
2. Alinea las fechas con el calendario de la BMV (días en que cotiza Peñoles).
3. Convierte precios a rendimientos logarítmicos (series estacionarias).
4. Arma las ventanas: n rezagos de las 6 series -> 5 rendimientos futuros.
5. Divide cronológicamente: 70 % entrenamiento, 15 % validación, 15 % prueba.
6. Escala con StandardScaler ajustado SOLO con el entrenamiento.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# -------------------------------------------------------------------------
# Parámetros del proyecto (iguales para todo el equipo)
# -------------------------------------------------------------------------
ACTIVO = "PE&OLES.MX"
EXOGENAS = ["GLD", "SLV", "MXN=X", "GDX", "^MXX"]
NOMBRES = {"PE&OLES.MX": "penoles", "GLD": "oro_gld", "SLV": "plata_slv",
           "MXN=X": "usd_mxn", "GDX": "mineras_gdx", "^MXX": "ipc_mxx"}
FECHA_INICIO = "2015-01-01"
FECHA_FIN = "2026-12-01"          # Fecha fija: la descarga siempre trae el mismo periodo
N_REZAGOS = 5                     # n: rezagos de cada serie (justificado en el notebook)
HORIZONTE = 5                     # Se predicen y_{k+1} ... y_{k+5}
PROP_TRAIN, PROP_VAL = 0.70, 0.15 # El 15 % restante es prueba

CARPETA_DATOS = Path(__file__).resolve().parent / "datos"
RUTA_CRUDOS = CARPETA_DATOS / "precios_crudos.csv"


# -------------------------------------------------------------------------
# 1. Descarga (una sola vez) y lectura de precios
# -------------------------------------------------------------------------
def descargar_precios(forzar=False):
    """Regresa los precios de cierre crudos (sin alinear) de las 6 series."""
    if RUTA_CRUDOS.exists() and not forzar:
        return pd.read_csv(RUTA_CRUDOS, index_col=0, parse_dates=True)

    import yfinance as yf
    tickers = [ACTIVO] + EXOGENAS
    datos = yf.download(tickers, start=FECHA_INICIO, end=FECHA_FIN,
                        auto_adjust=True, progress=False)["Close"]
    datos = datos[tickers].rename(columns=NOMBRES)
    datos.index = pd.to_datetime(datos.index).tz_localize(None)
    CARPETA_DATOS.mkdir(exist_ok=True)
    datos.to_csv(RUTA_CRUDOS)
    return datos


# -------------------------------------------------------------------------
# 2. Alineación de fechas y limpieza
# -------------------------------------------------------------------------
def alinear_precios(crudos):
    """
    Usa el calendario de la BMV: solo los días en que hubo precio de Peñoles.
    Si una exógena no cotizó ese día (festivo en EE. UU. o falla del dato), se
    usa su último precio conocido (forward fill), que es la información que
    realmente se tenía ese día. No se rellena hacia atrás para no usar datos
    del futuro.
    """
    precios = crudos.copy()
    precios = precios[precios["penoles"].notna()]          # calendario de la BMV
    precios = precios[precios["penoles"] > 0]               # descarta precios inválidos
    precios = precios.ffill(limit=5)                        # máx. 5 días seguidos de relleno
    precios = precios.dropna()                              # quita el arranque sin datos
    precios = precios[~precios.index.duplicated(keep="first")].sort_index()
    return precios


# -------------------------------------------------------------------------
# 3. Rendimientos logarítmicos
# -------------------------------------------------------------------------
def calcular_rendimientos(precios):
    """r_k = ln(P_k / P_{k-1}) para cada serie."""
    return np.log(precios / precios.shift(1)).dropna()


# -------------------------------------------------------------------------
# 4. Ventanas de entrada / salida
# -------------------------------------------------------------------------
def crear_ventanas(rend, n=N_REZAGOS, h=HORIZONTE):
    """
    Para cada día k:
      X_k = [serie_t0, serie_t1, ..., serie_t(n-1)] de las 6 series
            (t0 = día k, t1 = día k-1, ...)
      Y_k = [penoles_k+1, ..., penoles_k+h]
    """
    columnas = list(rend.columns)
    valores = rend.to_numpy()
    filas_x, filas_y, fechas = [], [], []
    for k in range(n - 1, len(rend) - h):
        ventana = valores[k - n + 1:k + 1][::-1]            # del día k hacia atrás
        filas_x.append(ventana.T.ravel())                    # agrupado por serie
        filas_y.append(rend["penoles"].to_numpy()[k + 1:k + 1 + h])
        fechas.append(rend.index[k])
    nombres_x = [f"{c}_t{i}" for c in columnas for i in range(n)]
    nombres_y = [f"penoles_t+{j}" for j in range(1, h + 1)]
    X = pd.DataFrame(filas_x, index=pd.DatetimeIndex(fechas, name="fecha"), columns=nombres_x)
    Y = pd.DataFrame(filas_y, index=X.index, columns=nombres_y)
    return X, Y


# -------------------------------------------------------------------------
# 5. Partición cronológica estricta
# -------------------------------------------------------------------------
def particion_cronologica(X, Y, prop_train=PROP_TRAIN, prop_val=PROP_VAL, h=HORIZONTE):
    """
    Divide por orden de fechas, sin mezclar. Entre un bloque y el siguiente se
    dejan h ventanas fuera (hueco) para que las salidas de la última ventana de
    entrenamiento (k+1...k+5) no coincidan con días de validación.
    """
    m = len(X)
    fin_train = int(m * prop_train)
    fin_val = int(m * (prop_train + prop_val))
    i_train = np.arange(0, fin_train - h)
    i_val = np.arange(fin_train, fin_val - h)
    i_test = np.arange(fin_val, m)
    return {nombre: (X.iloc[idx], Y.iloc[idx])
            for nombre, idx in [("train", i_train), ("val", i_val), ("test", i_test)]}


# -------------------------------------------------------------------------
# 6. Función principal
# -------------------------------------------------------------------------
def preparar_datos(n=N_REZAGOS, h=HORIZONTE, escalar=True, guardar=True):
    """
    Regresa un diccionario con:
      X_train, Y_train, X_val, Y_val, X_test, Y_test  -> arreglos numpy (escalados)
      fechas_train, fechas_val, fechas_test           -> fecha del día k de cada ventana
      escalador_x, escalador_y                        -> para regresar a rendimientos reales
      precios, rendimientos                           -> DataFrames completos
      nombres_x, nombres_y                            -> nombres de columnas
    Para regresar una predicción a rendimientos: escalador_y.inverse_transform(Y_pred)
    """
    precios = alinear_precios(descargar_precios())
    rend = calcular_rendimientos(precios)
    X, Y = crear_ventanas(rend, n, h)
    partes = particion_cronologica(X, Y, h=h)

    escalador_x, escalador_y = StandardScaler(), StandardScaler()
    escalador_x.fit(partes["train"][0])                    # SOLO entrenamiento
    escalador_y.fit(partes["train"][1])

    salida = {"precios": precios, "rendimientos": rend, "n": n, "h": h,
              "nombres_x": list(X.columns), "nombres_y": list(Y.columns),
              "escalador_x": escalador_x if escalar else None,
              "escalador_y": escalador_y if escalar else None}
    for nombre, (Xp, Yp) in partes.items():
        salida[f"fechas_{nombre}"] = Xp.index
        salida[f"X_{nombre}"] = escalador_x.transform(Xp) if escalar else Xp.to_numpy()
        salida[f"Y_{nombre}"] = escalador_y.transform(Yp) if escalar else Yp.to_numpy()
        if guardar:
            CARPETA_DATOS.mkdir(exist_ok=True)
            pd.DataFrame(salida[f"X_{nombre}"], index=Xp.index, columns=X.columns).join(
                pd.DataFrame(salida[f"Y_{nombre}"], index=Yp.index, columns=Y.columns)
            ).to_csv(CARPETA_DATOS / f"{nombre}_escalado.csv")
    if guardar:
        precios.to_csv(CARPETA_DATOS / "precios_alineados.csv")
        pd.DataFrame({"media_x": escalador_x.mean_, "desv_x": escalador_x.scale_},
                     index=X.columns).to_csv(CARPETA_DATOS / "parametros_escalador_x.csv")
        pd.DataFrame({"media_y": escalador_y.mean_, "desv_y": escalador_y.scale_},
                     index=Y.columns).to_csv(CARPETA_DATOS / "parametros_escalador_y.csv")
    return salida


if __name__ == "__main__":
    d = preparar_datos()
    print(f"Precios alineados: {len(d['precios'])} días "
          f"({d['precios'].index[0].date()} a {d['precios'].index[-1].date()})")
    for parte in ["train", "val", "test"]:
        f = d[f"fechas_{parte}"]
        print(f"{parte:5s}: X {d[f'X_{parte}'].shape} | Y {d[f'Y_{parte}'].shape} | "
              f"{f[0].date()} a {f[-1].date()}")
