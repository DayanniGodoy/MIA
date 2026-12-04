"""
simulacion.py — Parte II: simulación en tiempo real (flujo continuo).

Idea: nos paramos en un día k del bloque de PRUEBA (datos que ningún modelo vio)
y hacemos exactamente lo que haríamos en la vida real:

  1. Actualizar la ventana con los n rendimientos más recientes de las 6 series
     (solo datos hasta el día k; nunca del futuro).
  2. Escalarla con el escalador del entrenamiento y pronosticar k+1 ... k+5.
  3. Convertir los rendimientos pronosticados a precios:  P_{k+j} = P_k * exp(r_{k+1} + ... + r_{k+j}).
  4. Al llegar el día siguiente se "revela" el rendimiento real, se comparan los
     pronósticos que apuntaban a ese día y se actualiza el error acumulado.
  5. Avanzar un día y repetir.

Uso rápido:
    from simulacion import crear_simulador
    sim = crear_simulador(n_pasos=60)
    sim.ejecutar(pausa=0.1)             # consola + gráfica dinámica
    sim.resumen()                       # métricas finales por horizonte
"""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

HORIZONTES = [f"k+{i}" for i in range(1, 6)]
CARPETA_MODELOS, CARPETA_RES, CARPETA_IMG = Path("modelos"), Path("resultados"), Path("img")


def _en_notebook() -> bool:
    try:
        from IPython import get_ipython
        return get_ipython().__class__.__name__ == "ZMQInteractiveShell"
    except Exception:
        return False


# =====================================================================
#  Carga del modelo y de los datos
# =====================================================================
def cargar_modelo(nombre: str = "mejor", d: dict | None = None):
    """Regresa (nombre, modelo, escalador_x, escalador_y, n) desde la carpeta modelos/.

    nombre = "mejor" usa modelos/mejor_modelo.joblib (lo guardó la Parte I).
    nombre = "ADALINE", "MLP 1" o "MLP 2" usa modelos/<nombre sin espacios>.joblib
    y los escaladores de data_prep (son los mismos con los que se entrenó).
    """
    if nombre.lower() == "mejor":
        ruta = CARPETA_MODELOS / "mejor_modelo.joblib"
        if not ruta.exists():
            raise FileNotFoundError(f"No existe {ruta}. Corre primero: python main.py --reentrenar")
        p = joblib.load(ruta)
        return p["nombre"], p["modelo"], p["escalador_x"], p["escalador_y"], p.get("n")

    ruta = CARPETA_MODELOS / f"{nombre.lower().replace(' ', '')}.joblib"
    if not ruta.exists():
        raise FileNotFoundError(f"No existe {ruta}. Corre primero: python main.py --reentrenar")
    if d is None:
        raise ValueError("Para cargar un modelo individual se necesitan los escaladores de preparar_datos().")
    return nombre, joblib.load(ruta), d["escalador_x"], d["escalador_y"], d.get("n")


def crear_simulador(modelo: str = "mejor", fecha_inicio=None, n_pasos=None, d: dict | None = None):
    """Prepara todo (datos + modelo) y regresa un SimuladorTiempoReal listo para correr."""
    import data_prep as dp

    if d is None:
        d = dp.preparar_datos()
    nombre, red, esc_x, esc_y, n_modelo = cargar_modelo(modelo, d)
    n = d.get("n", getattr(dp, "N_REZAGOS", None))
    if n_modelo is not None and n is not None and n_modelo != n:
        raise ValueError(f"El modelo guardado usa n = {n_modelo} rezagos pero data_prep usa n = {n}. "
                         "Reentrena con: python main.py --reentrenar")

    precios = d["precios"] if "precios" in d else dp.alinear_precios(dp.descargar_precios())
    rend = dp.calcular_rendimientos(precios)
    X_ref, _ = dp.crear_ventanas(rend, n=n)          # solo para saber el orden de las columnas

    fechas = pd.DatetimeIndex(d["fechas_test"])
    if fecha_inicio is not None:
        fechas = fechas[fechas >= pd.Timestamp(fecha_inicio)]
    if n_pasos is not None:
        fechas = fechas[:int(n_pasos)]
    if len(fechas) == 0:
        raise ValueError("No hay días de prueba con esa FECHA_INICIO.")

    return SimuladorTiempoReal(red, esc_x, esc_y, precios, rend, list(X_ref.columns), fechas,
                               nombre=nombre, X_ref=X_ref)


# =====================================================================
#  Simulador
# =====================================================================
class SimuladorTiempoReal:
    def __init__(self, modelo, escalador_x, escalador_y, precios, rend, columnas_x, fechas_sim,
                 nombre="modelo", objetivo="penoles", X_ref=None):
        self.modelo, self.esc_x, self.esc_y = modelo, escalador_x, escalador_y
        self.nombre, self.obj = nombre, objetivo
        self.precio = precios[objetivo]
        self.rend = rend
        self.columnas_x = columnas_x
        self.fechas_sim = pd.DatetimeIndex(fechas_sim)
        self.X_ref = X_ref
        self.h = len(HORIZONTES)
        # Cada columna "serie_tL" = rendimiento de 'serie' L días antes de k
        self._mapa = [(c.rsplit("_t", 1)[0], int(c.rsplit("_t", 1)[1])) for c in columnas_x]
        self.n = max(l for _, l in self._mapa) + 1
        self.reiniciar()

    # ------------------------------------------------------------ estado
    def reiniciar(self):
        self.i = 0                         # índice del siguiente paso dentro de fechas_sim
        self.pronosticos = {}              # pos_k -> (r_hat[5], P_hat[5], P_k)
        self.eventos = []                  # una fila por pronóstico ya evaluado (fecha objetivo conocida)
        self.pasos = []                    # una fila por día simulado
        self.ventana_ok = None
        self._acum = {h: dict(n=0, se=0.0, ae=0.0, se0=0.0, acierto=0, ape=0.0) for h in range(1, self.h + 1)}
        self.hist_err = []                 # error acumulado después de cada paso (para la gráfica)

    @property
    def terminado(self):
        return self.i >= len(self.fechas_sim)

    # ------------------------------------------------------------ ventana
    def construir_ventana(self, pos: int) -> pd.DataFrame:
        """Ventana del día k (posición pos en rend), usando SOLO rendimientos hasta k."""
        valores = [self.rend[serie].iloc[pos - lag] for serie, lag in self._mapa]
        return pd.DataFrame([valores], columns=self.columnas_x)

    def _verificar_ventana(self, fecha, x):
        # Comprobación: la ventana armada en vivo debe ser idéntica a la de data_prep.crear_ventanas
        if self.X_ref is None or fecha not in self.X_ref.index:
            return None
        return bool(np.allclose(x.to_numpy().ravel(), self.X_ref.loc[fecha, self.columnas_x].to_numpy(dtype=float)))

    # ------------------------------------------------------------ un paso
    def paso(self) -> dict:
        """Avanza un día: revela el dato real de hoy, evalúa y pronostica k+1..k+5."""
        if self.terminado:
            raise StopIteration("La simulación ya terminó.")
        fecha = self.fechas_sim[self.i]
        pos = self.rend.index.get_loc(fecha)
        r_hoy = float(self.rend[self.obj].iloc[pos])

        # 1) Hoy se conoce r_k: se evalúan los pronósticos que apuntaban a hoy
        evaluados = self._evaluar_objetivo(pos)

        # 2) Ventana actualizada y pronóstico
        x = self.construir_ventana(pos)
        ok = self._verificar_ventana(fecha, x)
        if ok is not None:
            self.ventana_ok = ok if self.ventana_ok is None else (self.ventana_ok and ok)
        y_esc = self.modelo.predict(self.esc_x.transform(x))
        r_hat = self.esc_y.inverse_transform(np.asarray(y_esc).reshape(1, -1))[0]
        P_k = float(self.precio.loc[fecha])
        P_hat = P_k * np.exp(np.cumsum(r_hat))
        self.pronosticos[pos] = (r_hat, P_hat, P_k)

        info = dict(paso=self.i + 1, fecha=fecha, pos=pos, P_k=P_k, r_k=r_hoy,
                    ventana_obj=[self.rend[self.obj].iloc[pos - l] for l in range(self.n - 1, -1, -1)],
                    r_hat=r_hat, P_hat=P_hat, evaluados=evaluados, **self.error_acumulado())
        self.pasos.append({"fecha": fecha, "P_k": P_k, "r_k": r_hoy,
                           **{f"r_hat_{h}": r_hat[j] for j, h in enumerate(HORIZONTES)},
                           **{f"P_hat_{h}": P_hat[j] for j, h in enumerate(HORIZONTES)}})
        self.hist_err.append({"fecha": fecha, **self.error_acumulado()})
        self.i += 1
        return info

    def _evaluar_objetivo(self, pos: int) -> list:
        """Evalúa los pronósticos hechos en k-h para el horizonte h cuyo objetivo es el día pos."""
        r_real = float(self.rend[self.obj].iloc[pos])
        P_real = float(self.precio.loc[self.rend.index[pos]])
        evaluados = []
        for h in range(1, self.h + 1):
            origen = pos - h
            if origen not in self.pronosticos:
                continue
            r_hat, P_hat, _ = self.pronosticos[origen]
            e = r_real - r_hat[h - 1]
            a = self._acum[h]
            a["n"] += 1; a["se"] += e ** 2; a["ae"] += abs(e); a["se0"] += r_real ** 2
            a["acierto"] += int(np.sign(r_hat[h - 1]) == np.sign(r_real))
            a["ape"] += abs(P_hat[h - 1] / P_real - 1)
            fila = dict(fecha_origen=self.rend.index[origen], fecha_objetivo=self.rend.index[pos],
                        horizonte=f"k+{h}", r_real=r_real, r_hat=r_hat[h - 1], error=e,
                        P_real=P_real, P_hat=P_hat[h - 1])
            self.eventos.append(fila)
            evaluados.append(fila)
        return evaluados

    def cerrar(self):
        """Al terminar, los pronósticos de los últimos días todavía apuntan al futuro.
        Si los datos ya existen (sí existen, el bloque de prueba tiene 5 días más), se evalúan."""
        if not self.pronosticos:
            return
        ultimo = max(self.pronosticos)
        for pos in range(ultimo + 1, min(ultimo + self.h + 1, len(self.rend))):
            self._evaluar_objetivo(pos)
        self.hist_err.append({"fecha": self.rend.index[min(ultimo + self.h, len(self.rend) - 1)],
                              **self.error_acumulado()})

    # ------------------------------------------------------------ métricas
    def error_acumulado(self) -> dict:
        tot = sum(a["n"] for a in self._acum.values())
        if tot == 0:
            return dict(n_eval=0, rmse=np.nan, rmse0=np.nan, mae=np.nan, da=np.nan, mape=np.nan, rmse_k1=np.nan)
        rmse = np.mean([np.sqrt(a["se"] / a["n"]) for a in self._acum.values() if a["n"]])
        rmse0 = np.mean([np.sqrt(a["se0"] / a["n"]) for a in self._acum.values() if a["n"]])
        a1 = self._acum[1]
        return dict(n_eval=tot, rmse=rmse, rmse0=rmse0,
                    mae=sum(a["ae"] for a in self._acum.values()) / tot,
                    da=sum(a["acierto"] for a in self._acum.values()) / tot,
                    mape=sum(a["ape"] for a in self._acum.values()) / tot,
                    rmse_k1=np.sqrt(a1["se"] / a1["n"]) if a1["n"] else np.nan)

    def resumen(self) -> pd.DataFrame:
        """Tabla final por horizonte (rendimientos reales y error en precio)."""
        filas = {}
        for h, a in self._acum.items():
            if a["n"] == 0:
                continue
            filas[f"k+{h}"] = {"Pronósticos evaluados": a["n"],
                               "RMSE": np.sqrt(a["se"] / a["n"]), "RMSE predecir 0": np.sqrt(a["se0"] / a["n"]),
                               "MAE": a["ae"] / a["n"], "Acierto direccional": a["acierto"] / a["n"],
                               "Error % en precio (MAPE)": 100 * a["ape"] / a["n"]}
        t = pd.DataFrame(filas).T
        if len(t):
            t.loc["promedio"] = t.mean()
            t["Mejora vs. predecir 0 (%)"] = 100 * (1 - t["RMSE"] / t["RMSE predecir 0"])
        return t

    # ------------------------------------------------------------ consola
    def texto(self, info: dict, modo: str = "compacto", total: int | None = None) -> str:
        """Texto de consola de un paso ("compacto" = 1 línea, "completo" = tabla, "nada" = vacío)."""
        if modo == "nada":
            return ""
        total = total or len(self.fechas_sim)
        f = info["fecha"].date()
        txt_err = (f"RMSE acum {info['rmse']:.5f} vs pred.0 {info['rmse0']:.5f} | "
                   f"acierto dir. {100 * info['da']:5.1f}% | n={info['n_eval']}") if info["n_eval"] else "error acumulado: aún sin datos"
        if modo == "compacto":
            ev1 = [e for e in info["evaluados"] if e["horizonte"] == "k+1"]
            real = f"r_k real {100 * info['r_k']:+6.2f}%" + (f" (estimado {100 * ev1[0]['r_hat']:+5.2f}%)" if ev1 else " " * 18)
            return (f"[{info['paso']:>3}/{total}] {f} | P_k {info['P_k']:8.2f} | {real} | "
                    f"P(k+1..k+5) " + " ".join(f"{p:7.2f}" for p in info["P_hat"]) + f" | {txt_err}")
        L = ["─" * 92,
             f"Paso {info['paso']}/{total} | Día k = {f} | Precio real P_k = {info['P_k']:.2f} MXN",
             f"  Ventana (rend. Peñoles, de k-{self.n - 1} a k): " + " ".join(f"{100 * v:+.2f}%" for v in info["ventana_obj"])]
        if info["evaluados"]:
            L.append(f"  Hoy se revela r_k = {100 * info['r_k']:+.2f}%. Pronósticos que apuntaban a hoy:")
            for e in info["evaluados"]:
                L.append(f"     hecho el {e['fecha_origen'].date()} ({e['horizonte']}): {100 * e['r_hat']:+.2f}%  "
                         f"-> error {100 * e['error']:+.2f}%   | precio est. {e['P_hat']:.2f} vs real {e['P_real']:.2f}")
        L.append("  Pronóstico      " + "".join(f"{h:>10}" for h in HORIZONTES))
        L.append("  Rendimiento (%) " + "".join(f"{v:>+10.3f}" for v in info["r_hat"] * 100))
        L.append("  Precio (MXN)    " + "".join(f"{v:>10.2f}" for v in info["P_hat"]))
        L.append("  " + txt_err)
        return "\n".join(L)

    # ------------------------------------------------------------ gráfica
    def _crear_figura(self):
        import matplotlib.pyplot as plt
        fig, axs = plt.subplots(2, 2, figsize=(14, 8), gridspec_kw={"height_ratios": [1.3, 1]})
        fig.suptitle(f"Simulación en tiempo real — Peñoles — modelo: {self.nombre}", fontweight="bold")
        return fig, axs

    def dibujar(self, fig, axs, ventana=40, h_graf=1, futuro_real=True):
        ax_p, ax_r, ax_e, ax_d = axs[0, 0], axs[0, 1], axs[1, 0], axs[1, 1]
        for ax in axs.ravel():
            ax.clear(); ax.grid(alpha=0.3)
        if not self.pasos:
            return
        pos = self.rend.index.get_loc(self.pasos[-1]["fecha"])
        ini = max(0, pos - ventana + 1)
        fechas_v = self.rend.index[ini:pos + 1]

        # --- Panel 1: precio real, estimado un día antes, y abanico k+1..k+5 de hoy
        ax_p.plot(fechas_v, self.precio.loc[fechas_v], "k.-", lw=1.2, ms=4, label="Precio real (hasta hoy)")
        est = [(self.rend.index[p + 1], v[1][0]) for p, v in self.pronosticos.items()
               if ini <= p + 1 <= pos]
        if est:
            fe, ve = zip(*sorted(est))
            ax_p.plot(fe, ve, "o", color="tab:orange", ms=4, alpha=0.8, label="Estimado el día anterior (k+1)")
        r_hat, P_hat, P_k = self.pronosticos[pos]
        n_fut = min(self.h, len(self.rend) - 1 - pos)
        fechas_fut = list(self.rend.index[pos + 1:pos + 1 + n_fut])
        while len(fechas_fut) < self.h:                    # por si se acaban los datos
            fechas_fut.append(fechas_fut[-1] + pd.tseries.offsets.BDay() if fechas_fut else self.rend.index[pos] + pd.tseries.offsets.BDay())
        ax_p.plot([self.rend.index[pos]] + fechas_fut, [P_k, *P_hat], "o--", color="tab:red", lw=2, ms=5,
                  label="Pronóstico de hoy (k+1..k+5)")
        if futuro_real and n_fut:
            ax_p.plot([self.rend.index[pos]] + fechas_fut[:n_fut],
                      [P_k, *self.precio.loc[fechas_fut[:n_fut]]], "s:", color="gray", ms=4, alpha=0.7,
                      label="Lo que pasó (se revela después)")
        ax_p.axvline(self.rend.index[pos], color="tab:red", alpha=0.3)
        ax_p.set(title=f"Precio — día k = {self.rend.index[pos].date()}", ylabel="MXN")
        ax_p.legend(fontsize=8, loc="upper left")

        # --- Panel 2: rendimiento real vs. estimado (horizonte h_graf)
        ax_r.bar(fechas_v, 100 * self.rend[self.obj].loc[fechas_v], color="lightgray", label="Real")
        ev = [e for e in self.eventos if e["horizonte"] == f"k+{h_graf}" and e["fecha_objetivo"] >= fechas_v[0]]
        if ev:
            ax_r.plot([e["fecha_objetivo"] for e in ev], [100 * e["r_hat"] for e in ev], "o-",
                      color="tab:orange", ms=3, lw=1.2, label=f"Estimado {h_graf} día(s) antes")
        ax_r.axhline(0, color="k", lw=0.8)
        ax_r.set(title=f"Rendimiento diario: real vs. estimado (horizonte k+{h_graf})", ylabel="%")
        ax_r.legend(fontsize=8)

        # --- Panel 3: error acumulado
        he = pd.DataFrame(self.hist_err).dropna(subset=["rmse"])
        if len(he):
            ax_e.plot(he["fecha"], he["rmse"], color="tab:red", lw=2, label=f"{self.nombre}")
            ax_e.plot(he["fecha"], he["rmse0"], "--", color="gray", label="Predecir 0 (referencia)")
            ult = he.iloc[-1]
            ax_e.set_title(f"RMSE acumulado (prom. k+1..k+5): {ult['rmse']:.5f} vs {ult['rmse0']:.5f} "
                           f"({100 * (1 - ult['rmse'] / ult['rmse0']):+.2f}%)", fontsize=10)
            ax_e.legend(fontsize=8)
        ax_e.set_ylabel("RMSE (rend. log.)")

        # --- Panel 4: acierto direccional acumulado por horizonte
        da = [self._acum[h]["acierto"] / self._acum[h]["n"] if self._acum[h]["n"] else 0 for h in range(1, self.h + 1)]
        ns = [self._acum[h]["n"] for h in range(1, self.h + 1)]
        barras = ax_d.bar(HORIZONTES, [100 * v for v in da], color="tab:blue", alpha=0.8)
        for b, v, nn in zip(barras, da, ns):
            if nn:
                ax_d.text(b.get_x() + b.get_width() / 2, 100 * v + 1, f"{100 * v:.0f}%\n(n={nn})",
                          ha="center", fontsize=8)
        ax_d.axhline(50, color="k", ls="--", lw=1, label="Azar (50%)")
        ax_d.set(ylim=(0, 100), title="Acierto direccional acumulado", ylabel="%")
        ax_d.legend(fontsize=8, loc="lower right")
        for ax in (ax_p, ax_r, ax_e):
            ax.tick_params(axis="x", rotation=25, labelsize=8)
        fig.tight_layout()

    # ------------------------------------------------------------ ciclo principal
    def ejecutar(self, pausa=0.15, graficar=True, consola="compacto", paso_a_paso=False,
                 ventana=40, h_graf=1, futuro_real=True, redibujar_cada=1, guardar=True):
        """Corre la simulación completa mostrando consola y gráfica dinámica."""
        notebook = _en_notebook()
        fig = axs = None
        if graficar:
            import matplotlib.pyplot as plt
            if not notebook:
                plt.ion()
            fig, axs = self._crear_figura()
            if not notebook:
                plt.show(block=False)
        total = len(self.fechas_sim)
        print(f"Simulación en tiempo real | modelo: {self.nombre} | {total} días "
              f"({self.fechas_sim[0].date()} a {self.fechas_sim[-1].date()}) | ventana n = {self.n}")
        from collections import deque
        recientes = deque(maxlen=8)               # en el notebook se redibuja todo; se guardan las últimas líneas
        modo = "completo" if (paso_a_paso and consola != "nada") else consola
        try:
            while not self.terminado:
                info = self.paso()
                linea = self.texto(info, modo, total)
                ultimo = self.terminado
                redibuja = graficar and (info["paso"] % redibujar_cada == 0 or ultimo)
                if notebook and redibuja:
                    from IPython.display import clear_output, display
                    self.dibujar(fig, axs, ventana, h_graf, futuro_real)
                    clear_output(wait=True)
                    display(fig)
                    if linea:
                        recientes.append(linea)
                        print("\n".join(recientes))
                    if pausa:
                        time.sleep(pausa)
                else:
                    if linea:
                        recientes.append(linea)
                        print(linea)
                    if redibuja:
                        import matplotlib.pyplot as plt
                        self.dibujar(fig, axs, ventana, h_graf, futuro_real)
                        fig.canvas.draw_idle()
                        plt.pause(max(pausa, 0.001))
                    elif pausa:
                        time.sleep(pausa)
                if paso_a_paso and not ultimo:
                    if input("  [ENTER] siguiente día | q + ENTER para terminar: ").strip().lower() == "q":
                        break
        except KeyboardInterrupt:
            print("\nSimulación detenida por el usuario.")
        self.cerrar()
        if graficar:
            self.dibujar(fig, axs, ventana, h_graf, futuro_real)
            if notebook:
                from IPython.display import clear_output, display
                clear_output(wait=True)
                display(fig)
            else:
                fig.canvas.draw_idle()
        self._imprimir_final()
        if guardar:
            self.guardar(fig)
        if graficar and notebook:
            import matplotlib.pyplot as plt
            plt.close(fig)
        return fig

    def _imprimir_final(self):
        print("\n" + "=" * 92)
        print(f"RESULTADO DE LA SIMULACIÓN — {self.nombre} — {len(self.pasos)} días simulados")
        if self.ventana_ok is not None:
            print(f"Comprobación: ventanas armadas en vivo = ventanas de data_prep -> {'OK' if self.ventana_ok else 'DIFERENTES'}")
        t = self.resumen()
        if len(t):
            with pd.option_context("display.width", 200, "display.max_columns", 20):
                print(t.round(5).to_string())
            p = t.loc["promedio"]
            print(f"\nLectura: RMSE {p['RMSE']:.5f} contra {p['RMSE predecir 0']:.5f} de predecir 0 "
                  f"({p['Mejora vs. predecir 0 (%)']:+.2f}%), acierto direccional {100 * p['Acierto direccional']:.1f}%, "
                  f"error medio en precio {p['Error % en precio (MAPE)']:.2f}%.")
        print("=" * 92)

    def guardar(self, fig=None):
        CARPETA_RES.mkdir(exist_ok=True); CARPETA_IMG.mkdir(exist_ok=True)
        pd.DataFrame(self.pasos).to_csv(CARPETA_RES / "simulacion_pronosticos.csv", index=False)
        pd.DataFrame(self.eventos).to_csv(CARPETA_RES / "simulacion_errores.csv", index=False)
        self.resumen().to_csv(CARPETA_RES / "simulacion_resumen.csv")
        if fig is not None:
            fig.savefig(CARPETA_IMG / "simulacion_final.png", dpi=120)
        print(f"Guardado: {CARPETA_RES}/simulacion_*.csv" + (f" y {CARPETA_IMG}/simulacion_final.png" if fig is not None else ""))

    # ------------------------------------------------------------ respaldo en GIF
    def guardar_gif(self, ruta=CARPETA_IMG / "simulacion.gif", fps=6, ventana=40, h_graf=1, futuro_real=True):
        """Vuelve a correr la simulación sin mostrarla y la guarda como GIF (respaldo para la demo)."""
        import matplotlib
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation, PillowWriter
        Path(ruta).parent.mkdir(exist_ok=True)
        backend = matplotlib.get_backend()
        plt.ioff()
        self.reiniciar()
        fig, axs = self._crear_figura()

        def cuadro(_):
            if not self.terminado:
                self.paso()
            self.dibujar(fig, axs, ventana, h_graf, futuro_real)

        anim = FuncAnimation(fig, cuadro, frames=len(self.fechas_sim), repeat=False)
        anim.save(ruta, writer=PillowWriter(fps=fps), dpi=70)
        plt.close(fig)
        self.cerrar()
        print(f"GIF guardado en {ruta}  (backend {backend})")
        return ruta
