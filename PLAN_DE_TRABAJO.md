# Plan de trabajo

Desarrollar un sistema para predecir la cancelación de reservas, comparar los modelos exigidos y ofrecer predicciones mediante una API.

## Distribución del trabajo

| Parte | Contenido |
| --- | --- |
| 1. Notebook de EDA | Explorar los datos, analizar las variables y documentar los problemas detectados y las decisiones de preprocesado. |
| 2. Notebook de preprocesado | Explicar y comprobar la limpieza, el tratamiento de nulos, la codificación de categorías y el escalado. |
| 3. Notebook de entrenamiento | Entrenar y comparar los modelos, seleccionar el mejor mediante validación y evaluarlo en test. Mostrar métricas, gráficos y conclusiones. |
| 4. API y automatización | Organizar el código reutilizable en módulos, automatizar el entrenamiento y crear una API con FastAPI que utilice el modelo guardado para predecir nuevas reservas. |

## Fases del proyecto

1. **EDA:** estudiar el dataset y justificar las decisiones sobre los datos.
2. **Preprocesado:** separar entrenamiento y test, aplicar las decisiones de limpieza y preparar las variables para cada modelo. Ajustar las transformaciones únicamente con los datos de entrenamiento correspondientes.
3. **Entrenamiento:** comparar regresión logística, árbol de decisión, Random Forest, Gradient Boosting y una red neuronal multicapa con Keras de TensorFlow. Utilizar las mismas particiones y métricas, seleccionando las opciones mediante validación.
4. **Evaluación final:** evaluar el modelo seleccionado en test, analizar sus resultados y guardar el modelo junto con su preprocesado.
5. **API y automatización:** permitir ejecutar el flujo desde los datos hasta el modelo guardado y ofrecer predicciones mediante `/predict`, con `/health` para comprobar el estado del servicio.
6. **Entrega:** completar la documentación, recoger resultados y limitaciones, indicar las aportaciones de cada integrante y preparar la demostración.

Los notebooks servirán para explicar y mostrar el trabajo. El código reutilizable permitirá ejecutar el mismo proceso automáticamente y utilizar el modelo desde la API.
