"""
config.py — Parámetros de la simulación en tiempo real (Parte II) y de la demo.

>>> SI EL PROFE PIDE CAMBIAR ALGO EN VIVO, SE CAMBIA AQUÍ <<<
(o desde la terminal con argumentos: python main.py --help)

Los parámetros de los DATOS (número de rezagos n, fechas, proporciones de la
partición) viven en data_prep.py. Si se cambian, hay que reentrenar los modelos:
    python main.py --reentrenar
"""

# ------------------------------------------------------------------ Modelo
# "mejor"  -> el que eligió la Parte I (modelos/mejor_modelo.joblib, hoy MLP 1)
# "ADALINE", "MLP 1" o "MLP 2" -> fuerza ese modelo (modelos/<nombre>.joblib)
MODELO = "mejor"

# --------------------------------------------------- Bloque que se simula
# Se recorre el conjunto de PRUEBA (datos más recientes, ningún modelo los vio).
FECHA_INICIO = None        # None = primer día de prueba. Ejemplo: "2026-06-01"
N_PASOS = 60               # días que avanza la simulación. None = todo el bloque (448)

# -------------------------------------------------------- Ritmo de la demo
PAUSA = 0.15               # segundos entre pasos (0 = lo más rápido posible)
PASO_A_PASO = False        # True = espera ENTER en cada día (para explicar en clase)

# ------------------------------------------------------------- Gráficas
GRAFICAR = True            # False = solo consola
VENTANA_GRAFICA = 40       # cuántos días hacia atrás se ven en las gráficas
HORIZONTE_GRAFICA = 1      # qué horizonte se dibuja en el panel de rendimientos (1 a 5)
MOSTRAR_FUTURO_REAL = True # dibuja en gris lo que realmente pasó en k+1..k+5 (se "revela" después)
REDIBUJAR_CADA = 1         # redibuja cada cuántos pasos (subirlo si la compu va lenta)

# -------------------------------------------------------------- Consola
CONSOLA = "compacto"       # "compacto" (1 línea por día), "completo" (tabla por día) o "nada"

# --------------------------------------------------------------- Salidas
GUARDAR_RESULTADOS = True  # guarda resultados/simulacion_*.csv e img/simulacion_final.png
GUARDAR_GIF = False        # además genera img/simulacion.gif (respaldo por si falla la demo en vivo)

# --------------------------------------------------------- Entrenamiento
REENTRENAR = False         # True = vuelve a correr mlp2_evaluacion.py antes de simular
