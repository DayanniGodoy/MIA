"""
main.py — Flujo completo del Proyecto 3 (Peñoles), listo para correr en vivo.

    [1/3] Datos       -> data_prep.py         (descarga/lee, alinea, ventanas, partición, escalado)
    [2/3] Modelos     -> mlp2_evaluacion.py   (ADALINE, MLP 1, MLP 2 y elección del mejor)
                         Solo se reentrena si no existen los modelos o si se pide --reentrenar.
    [3/3] Simulación  -> simulacion.py        (flujo continuo sobre el bloque de prueba)

Ejemplos (desde la carpeta del proyecto):
    python main.py                                   # demo con los valores de config.py
    python main.py --pasos 30 --pausa 0.05           # más corta y más rápida
    python main.py --inicio 2026-06-01 --pasos 40    # empezar en otra fecha
    python main.py --modelo "MLP 2"                  # simular con otro modelo
    python main.py --paso-a-paso                     # ENTER para avanzar cada día
    python main.py --todo --sin-grafica              # los 448 días, solo consola
    python main.py --reentrenar                      # vuelve a entrenar todo antes de simular
    python main.py --gif                             # guarda img/simulacion.gif de respaldo
"""
import argparse
import os
import runpy
import sys
import time
from pathlib import Path

# Siempre se trabaja desde la carpeta del proyecto (para que encuentre datos/, modelos/, etc.)
CARPETA = Path(__file__).resolve().parent
os.chdir(CARPETA)
try:                                   # evita errores de acentos/símbolos en la consola de Windows
    sys.stdout.reconfigure(errors="replace")
except Exception:
    pass
sys.path.insert(0, str(CARPETA))

import config as cfg  # noqa: E402
import matplotlib  # noqa: E402

_backend_interactivo = matplotlib.get_backend()


def leer_argumentos():
    p = argparse.ArgumentParser(description="Proyecto 3 — Peñoles: datos -> modelos -> simulación en tiempo real")
    p.add_argument("--modelo", default=cfg.MODELO, help='"mejor", "ADALINE", "MLP 1" o "MLP 2"')
    p.add_argument("--inicio", default=cfg.FECHA_INICIO, help="fecha de inicio dentro de prueba (AAAA-MM-DD)")
    p.add_argument("--pasos", type=int, default=cfg.N_PASOS, help="días a simular")
    p.add_argument("--todo", action="store_true", help="simula todo el bloque de prueba")
    p.add_argument("--pausa", type=float, default=cfg.PAUSA, help="segundos entre pasos")
    p.add_argument("--paso-a-paso", action="store_true", default=cfg.PASO_A_PASO, help="ENTER para avanzar")
    p.add_argument("--sin-grafica", action="store_true", default=not cfg.GRAFICAR, help="solo consola")
    p.add_argument("--horizonte", type=int, default=cfg.HORIZONTE_GRAFICA, choices=range(1, 6),
                   help="horizonte que se dibuja en el panel de rendimientos")
    p.add_argument("--ventana", type=int, default=cfg.VENTANA_GRAFICA, help="días visibles en la gráfica")
    p.add_argument("--consola", default=cfg.CONSOLA, choices=["compacto", "completo", "nada"])
    p.add_argument("--reentrenar", action="store_true", default=cfg.REENTRENAR)
    p.add_argument("--gif", action="store_true", default=cfg.GUARDAR_GIF, help="guarda img/simulacion.gif")
    return p.parse_args()


def titulo(txt):
    print("\n" + "=" * 92 + f"\n{txt}\n" + "=" * 92)


def paso_datos():
    titulo("[1/3] DATOS — data_prep.py")
    import data_prep as dp
    t0 = time.time()
    d = dp.preparar_datos()
    for parte, nombre in [("train", "Entrenamiento"), ("val", "Validación"), ("test", "Prueba")]:
        f = d[f"fechas_{parte}"]
        print(f"  {nombre:<14} {len(f):>5} ventanas  ({f[0].date()} a {f[-1].date()})  X {tuple(d[f'X_{parte}'].shape)}")
    print(f"  Rezagos n = {d.get('n')} | horizontes = {d.get('h', 5)} | listo en {time.time() - t0:.1f} s")
    return d


def paso_modelos(d, reentrenar):
    titulo("[2/3] MODELOS — ADALINE, MLP 1, MLP 2")
    ruta = Path("modelos") / "mejor_modelo.joblib"
    if ruta.exists() and not reentrenar:
        import joblib
        try:
            p = joblib.load(ruta)
        except Exception as e:             # p. ej. se guardó con otra versión de numpy o scikit-learn
            print(f"  No se pudo abrir el modelo guardado ({type(e).__name__}): se reentrena.")
            p = None
        if p is None:
            pass
        elif p.get("n") not in (None, d.get("n")):
            print(f"  El modelo guardado usa n = {p.get('n')} y data_prep usa n = {d.get('n')}: se reentrena.")
        else:
            print(f"  Se usan los modelos ya entrenados de modelos/ (mejor: {p['nombre']}).")
            print("  Para entrenar de nuevo: python main.py --reentrenar")
            return
    if not Path("mlp2_evaluacion.py").exists():
        sys.exit("  ERROR: no encuentro mlp2_evaluacion.py en la carpeta del proyecto.")
    print("  Entrenando con mlp2_evaluacion.py (puede tardar unos minutos)...")
    import matplotlib
    matplotlib.use("Agg")                      # las gráficas de entrenamiento se guardan en img/ sin abrir ventanas
    import matplotlib.pyplot as plt
    show_original = plt.show
    plt.show = lambda *a, **k: None
    try:
        t0 = time.time()
        runpy.run_path("mlp2_evaluacion.py", run_name="__main__")
        print(f"  Entrenamiento terminado en {time.time() - t0:.0f} s")
    finally:
        plt.show = show_original
        plt.close("all")
        matplotlib.use(_backend_interactivo, force=True)


def paso_simulacion(d, a):
    titulo("[3/3] SIMULACIÓN EN TIEMPO REAL — simulacion.py")
    from simulacion import crear_simulador
    sim = crear_simulador(modelo=a.modelo, fecha_inicio=a.inicio, n_pasos=None if a.todo else a.pasos, d=d)
    sim.ejecutar(pausa=a.pausa, graficar=not a.sin_grafica, consola=a.consola, paso_a_paso=a.paso_a_paso,
                 ventana=a.ventana, h_graf=a.horizonte, futuro_real=cfg.MOSTRAR_FUTURO_REAL,
                 redibujar_cada=cfg.REDIBUJAR_CADA, guardar=cfg.GUARDAR_RESULTADOS)
    if a.gif:
        print("Generando GIF de respaldo...")
        sim.guardar_gif(ventana=a.ventana, h_graf=a.horizonte, futuro_real=cfg.MOSTRAR_FUTURO_REAL)
    return sim


if __name__ == "__main__":
    a = leer_argumentos()
    d = paso_datos()
    paso_modelos(d, a.reentrenar)
    paso_simulacion(d, a)
    if not a.sin_grafica:
        import matplotlib.pyplot as plt
        if plt.get_fignums():
            print("\nCierra la ventana de la gráfica para terminar.")
            plt.ioff()
            plt.show()
