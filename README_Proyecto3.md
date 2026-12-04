# Proyecto 3 · Redes Neuronales Multicapa (Peñoles)

Predicción de los 5 rendimientos futuros de PE&OLES.MX con GLD, SLV, MXN=X, GDX y ^MXX como variables exógenas.

## Correr todo (un solo comando)

```bash
pip install -r requirements.txt
python main.py
```

`main.py` hace el flujo completo:

| Paso | Archivo | Qué hace |
|---|---|---|
| 1. Datos | `data_prep.py` | La primera vez descarga de Yahoo Finance (**requiere internet**) y guarda `datos/precios_crudos.csv`. Después siempre lee ese CSV. |
| 2. Modelos | `mlp2_evaluacion.py` + `modelos_mlp.py` | Entrena ADALINE, MLP 1 y MLP 2, los compara en prueba y guarda el mejor en `modelos/mejor_modelo.joblib`. Solo corre si no existen los modelos o con `--reentrenar`. |
| 3. Simulación | `simulacion.py` | Parte II: recorre el bloque de prueba día por día, pronostica k+1…k+5 y muestra en vivo reales vs. estimados y el error acumulado. |

Los parámetros de la demo están en `config.py`. Opciones: `python main.py --help`. Guion de la presentación: `GUION_DEMO.md`.

## Archivos

- `data_prep.py`: datos, alineación, rendimientos, ventanas, partición 70/15/15 y escalamiento (Persona 1). **Todos lo usan.**
- `modelos_mlp.py`: ADALINE, entrenamiento de MLP con early stopping cronológico y métricas (Personas 2 y 3).
- `mlp2_evaluacion.py`: MLP 2, sobreajuste, comparación en prueba y elección del mejor modelo (Persona 3).
- `simulacion.py`: simulación en tiempo real (Persona 4).
- `config.py`: parámetros que se pueden cambiar en vivo.
- `main.py`: integra todo.
- `MIA_Proyecto3.ipynb`: notebook completo (Parte I y Parte II).
- `GUION_DEMO.md`: guion de la demo, cambios en vivo y qué hacer si algo falla.

## Carpetas que se generan

- `datos/`: precios crudos, alineados y conjuntos escalados.
- `modelos/`: `adaline.joblib`, `mlp1.joblib`, `mlp2.joblib`, `mejor_modelo.joblib`.
- `resultados/`: tablas CSV (búsqueda, métricas de prueba, simulación).
- `img/`: gráficas (incluye `simulacion_final.png` y, con `--gif`, `simulacion.gif`).

Suban `datos/precios_crudos.csv` al repo después de la primera descarga para que todos usen exactamente los mismos datos.
