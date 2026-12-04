# Guion de la demo — Proyecto 3 (Peñoles) · Parte II

Duración sugerida: **6 a 8 minutos**. Se corre desde la terminal, en la carpeta del proyecto.

---

## 0. Antes de la clase (checklist)

- [ ] En la carpeta del proyecto están: `data_prep.py`, `modelos_mlp.py`, `mlp2_evaluacion.py`, `simulacion.py`, `config.py`, `main.py` y el notebook.
- [ ] Existe `datos/precios_crudos.csv` (así **no se necesita internet**: data_prep lo lee en vez de descargar).
- [ ] Correr `python main.py` una vez con internet: descarga los datos y entrena los modelos (unos 2 minutos). Después ya no necesita internet.
- [ ] Probar una vez: `python main.py --pasos 10 --pausa 0`
- [ ] Generar el GIF de respaldo: `python main.py --gif --sin-grafica` → `img/simulacion.gif`
- [ ] Dejar la terminal con letra grande y la ventana de la gráfica a un lado.

---

## 1. Introducción (≈ 1 min)

> "En la Parte I comparamos ADALINE, MLP 1 y MLP 2 con los mismos datos. El mejor en RMSE de prueba fue la **MLP 1** (una capa de 4 neuronas, tanh, alpha = 1). Ahora la ponemos a trabajar **como si estuviéramos en tiempo real**, sobre el bloque de prueba: datos de febrero de 2025 a noviembre de 2026 que el modelo nunca vio."

## 2. Correr el flujo completo (≈ 1 min)

```bash
python main.py
```

Mientras corre, explicar las 3 etapas que se imprimen:

1. **[1/3] Datos** — data_prep alinea con el calendario de la BMV, calcula rendimientos log, arma ventanas de 5 rezagos × 6 series = 30 entradas, partición 70/15/15 cronológica y escalado con el entrenamiento.
2. **[2/3] Modelos** — usa los modelos ya entrenados (para reentrenar: `--reentrenar`).
3. **[3/3] Simulación** — empieza el flujo continuo.

## 3. Explicar la simulación mientras avanza (≈ 3 min)

**Qué pasa en cada día k** (señalar la consola):
1. Se **revela** el rendimiento real de hoy y se compara con lo que se pronosticó ayer (k+1), antier (k+2)… hasta hace 5 días (k+5). Con eso se actualiza el **error acumulado**.
2. Se **actualiza la ventana**: entra el dato de hoy, sale el más viejo. Solo se usan datos hasta k.
3. Se **pronostica** k+1…k+5 (rendimientos) y se pasa a precio: P̂(k+j) = P(k)·exp(r̂(k+1)+…+r̂(k+j)).

**Qué muestra la gráfica** (señalar cada panel):
- **Arriba izq.:** precio real (negro), lo estimado el día anterior (naranja), pronóstico de hoy a 5 días (rojo) y lo que realmente pasó (gris, se revela después).
- **Arriba der.:** rendimiento diario real (barras) vs. estimado.
- **Abajo izq.:** RMSE acumulado del modelo contra predecir 0.
- **Abajo der.:** acierto direccional acumulado por horizonte.

## 4. Resultados (≈ 1 min)

Al terminar se imprime la tabla por horizonte. Mensajes clave:
- "Si corremos **todo el bloque** (`--todo`), la simulación da **exactamente** las métricas de prueba de la Parte I → el flujo en tiempo real no usa información del futuro." (Está comprobado en el notebook, sección Parte II‑4.)
- "El error en **rendimiento** casi no crece de k+1 a k+5, pero el error en **precio** sí, porque el precio de k+5 acumula 5 rendimientos."
- "El modelo apenas iguala a predecir 0: los rendimientos diarios de Peñoles son casi ruido. Es la misma conclusión de la Parte I."

## 5. Cierre / preguntas (≈ 1 min)

Ofrecer: "Si quiere, cambiamos un parámetro en vivo" → ver la tabla de abajo.

---

## Cambios en vivo: qué pedir → qué escribir

Todo se puede hacer **sin editar código** con argumentos. Si se prefiere editar, está en `config.py` (todo comentado).

| Si el profe pide… | Comando | O en `config.py` |
|---|---|---|
| Ir más rápido / más lento | `python main.py --pausa 0.02` (o `0.5`) | `PAUSA` |
| Menos / más días | `python main.py --pasos 20` | `N_PASOS` |
| Todo el bloque de prueba | `python main.py --todo --pausa 0` | `N_PASOS = None` |
| Empezar en otra fecha | `python main.py --inicio 2026-06-01` | `FECHA_INICIO` |
| Ver otro modelo | `python main.py --modelo "MLP 2"` (o `ADALINE`) | `MODELO` |
| Explicar día por día | `python main.py --paso-a-paso` (ENTER avanza, `q` termina) | `PASO_A_PASO` |
| Ver el horizonte k+5 en la gráfica | `python main.py --horizonte 5` | `HORIZONTE_GRAFICA` |
| Ver más historia en la gráfica | `python main.py --ventana 80` | `VENTANA_GRAFICA` |
| Más detalle en consola | `python main.py --consola completo` | `CONSOLA` |
| Solo consola (si falla la ventana) | `python main.py --sin-grafica` | `GRAFICAR = False` |
| Cambiar el número de rezagos n | editar `N_REZAGOS` en `data_prep.py` y luego `python main.py --reentrenar` | — |
| Cambiar la arquitectura / alpha de la MLP 2 | editar `OCULTA_2`, `ALPHA_2`, `ACTIVACION_2` (y `BUSCAR = False`) en `mlp2_evaluacion.py`, luego `--reentrenar` | — |
| Elegir el mejor modelo con otra métrica | `CRITERIO = "MAE"` o `"Acierto direccional"` en `mlp2_evaluacion.py`, luego `--reentrenar` | — |

> Reentrenar tarda unos minutos por la búsqueda de la MLP 2. Para que sea rápido en vivo, poner `BUSCAR = False` en `mlp2_evaluacion.py`.

Se pueden combinar: `python main.py --modelo "MLP 2" --inicio 2026-03-01 --pasos 30 --horizonte 5`

---

## Si algo falla

| Problema | Solución |
|---|---|
| No hay internet | No importa si existe `datos/precios_crudos.csv`. |
| La ventana de la gráfica no abre o se congela | `python main.py --sin-grafica`, y mostrar `img/simulacion.gif` |
| "El modelo guardado usa n = … pero data_prep usa n = …" | Se cambió `N_REZAGOS`: `python main.py --reentrenar` |
| "No se pudo abrir el modelo guardado" o "… is not a known BitGenerator" | Se guardó con otra versión de numpy. `main.py` reentrena solo (unos 2 minutos). Correrlo antes de clase en la compu de la demo. |
| "No existe modelos/mejor_modelo.joblib" | `python main.py --reentrenar` |
| "No hay días de prueba con esa FECHA_INICIO" | La fecha debe estar entre 2025‑02‑10 y 2026‑11‑23 |
| Se quiere detener a la mitad | `Ctrl + C` (igual imprime el resumen con lo que llevaba) |

## Preguntas probables

- **¿Por qué predicción directa y no iterativa?** Las entradas incluyen 5 exógenas; para iterar habría que pronosticarlas también. Además la directa no acumula error entre horizontes.
- **¿Se usa información del futuro?** No. La ventana del día k solo usa datos hasta k, el escalador se ajustó solo con entrenamiento, y cada pronóstico se evalúa hasta que llega su fecha. La comprobación contra la Parte I y la de las ventanas (`OK` al final) lo confirman.
- **¿Por qué el error en precio crece con el horizonte si el de rendimiento no?** Porque P̂(k+5) suma 5 rendimientos pronosticados; cada uno añade su error.
- **¿Sirve para invertir?** No con estos resultados: apenas iguala a predecir 0 y el acierto direccional no supera a decir siempre "sube".
