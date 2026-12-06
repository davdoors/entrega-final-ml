# Predicción de cancelaciones de reservas

**Participantes:** David Dorado y David Blanco.

Proyecto de clasificación binaria para comparar cinco algoritmos y predecir si una reserva de hotel se cancelará. Desarrollamos un par de notebooks que contienen el análisis, las decisiones y las conclusiones.

## Notebooks

- [exploratory_data_analisys.ipynb](exploratory_data_analisys.ipynb): revisión de las variables, nulos, valores atípicos y decisiones de limpieza.
- [preprocessing_and_train.ipynb](preprocessing_and_train.ipynb): preprocesamiento, comparación de los cinco algoritmos, selección final, métricas, gráficos y prueba de la API.

Sus resultados guardados se pueden consultar sin repetir los entrenamientos. El código de la API está en `api/` y el flujo de machine learning en `ml/`.

## Preparar el entorno con uv

Entorno utilizado: **Python 3.12.15** y **uv 0.13.5**. Instala [uv](https://docs.astral.sh/uv/getting-started/installation/) si todavía no lo tienes.

Desde la raíz del proyecto:

```bash
uv sync --locked
```

Esto crea `.venv` e instala las versiones de `uv.lock`, incluidas las herramientas para los notebooks. No hace falta activar el entorno para usar `uv run`. Si no encuentra la versión de Python indicada en `.python-version`, uv intentará descargarla.

- `pyproject.toml`: dependencias directas de la API y ML; el grupo `dev` contiene las herramientas de notebooks y comprobación HTTP y se instala por defecto.
- `uv.lock`: versiones resueltas y hashes de los paquetes. 
- `.python-version`: versión de Python utilizada.

En el editor, selecciona el intérprete o kernel de `.venv` para ejecutar los notebooks.

Conservamos `requirements.txt` como exportación de compatibilidad para la entrega. No se mantiene a mano. Para regenerarlo desde el lockfile:

```bash
uv export --locked --all-groups --no-hashes --no-emit-project -o requirements.txt
```

Los datos deben estar en `Problema/data/dataset_practica_final.csv`.

## Usar la API

Arranca la API desde la raíz del proyecto:

```bash
uv run --locked python -m uvicorn api.main:app --reload
```

Abre [Swagger](http://127.0.0.1:8000/docs) para probar los endpoints.

### POST /train

Pulsa **Try it out → Execute**, sin enviar un body. El flujo entrena y compara los cinco algoritmos, elige al ganador por validación, separa 50 reservas para ejemplos, evalúa el test restante y guarda:

- `artifacts/model.joblib`: modelo y preprocesamiento.
- `artifacts/training_results.json`: comparación y métricas finales.
- `artifacts/confusion_matrix.png` y `artifacts/roc_curve.png`: gráficos de evaluación.

El modelo generado no se incluye en Git por su tamaño. Al clonar el proyecto, ejecuta `/train` para crearlo. Las métricas y los gráficos sí se conservan en el repositorio.

**El entrenamiento puede tardar varios minutos. Hay que tener paciencia.** La petición permanece abierta hasta terminar. Mira la terminal donde arrancaste la API: mostrará las etapas, el modelo en curso, los ajustes de validación y el avance de las épocas de Keras. Swagger muestra la respuesta al final, no el progreso. ++No vuelvas a lanzar el entrenamiento mientras sigue en curso; el tiempo depende del equipo++.

La respuesta incluye `status`, `winner`, `comparison` y `test_metrics`. Cada ejecución sustituye los artefactos anteriores. El análisis de los resultados está al final del notebook de entrenamiento.

### POST /predict

Necesita un modelo guardado. Si ya existe `artifacts/model.joblib`, no hace falta volver a entrenar para probar predicciones.

1. Abre un `reserva_*.json` de `examples/predictions/`.
2. En **POST /predict**, pulsa **Try it out**.
3. Pega el JSON completo en el cuerpo y pulsa **Execute**.

La respuesta contiene `prediction` (`0`: no cancela; `1`: cancela) y `cancellation_probability`, entre 0 y 1.

Los datos incorrectos devuelven 422. Si falta el modelo, la API devuelve 503 e indica que ejecutes `/train`. No envíes `is_canceled`, los campos de estado final ni los indicadores calculados por el pipeline.

## Las 50 reservas de ejemplo

Durante `/train`, después de elegir el ganador y antes de evaluarlo, se extraen 50 reservas aleatorias del test inicial, con semilla 42. Se guardan en `examples/predictions/` como JSON individuales, listos para copiar y pegar.

Esas 50 reservas no se utilizan para entrenar, seleccionar ni evaluar al modelo. De las 23.878 reservas del test inicial, las 23.828 restantes se usan para la evaluación final.

El [README de ejemplos](examples/predictions/README.md) contiene el índice original y el resultado real de cada reserva. Los JSON se generan al entrenar, están ignorados por Git y pueden borrarse: `/train` vuelve a crearlos. Envía un solo objeto por petición, no la lista completa.

Para interpretar los resultados, las limitaciones y la elección del ganador, consulta los notebooks. No hay un informe teórico separado.
