# Plan de trabajo

Desarrollar un sistema para predecir la cancelación de reservas, comparar los modelos exigidos y ofrecer predicciones mediante una API.

## Distribución del trabajo

| Parte | Contenido |
| --- | --- |
| 1. Notebook de EDA | Explorar los datos, analizar las variables y documentar los problemas detectados y las decisiones de preprocesado. |
| 2. Notebook de preprocesado y entrenamiento (`preprocessing_and_train.ipynb`) | Explicar y comprobar la limpieza y las transformaciones. Integrar el preprocesado con cada modelo en pipelines, comparar mediante validación y evaluar el modelo seleccionado en test. Mostrar métricas, gráficos y conclusiones. |
| 3. API y automatización | Organizar el código reutilizable en módulos, automatizar el entrenamiento y crear una API con FastAPI que utilice el modelo guardado para predecir nuevas reservas. |

## Fases del proyecto

1. **EDA:** estudiar el dataset y justificar las decisiones sobre los datos.
2. **Preprocesado:** separar entrenamiento y test, aplicar las decisiones de limpieza y preparar las variables para cada modelo. Ajustar las transformaciones únicamente con los datos de entrenamiento correspondientes.
3. **Entrenamiento:** comparar regresión logística, árbol de decisión, Random Forest, Gradient Boosting y una red neuronal multicapa con Keras de TensorFlow. Utilizar las mismas particiones y métricas, seleccionando las opciones mediante validación.
4. **Evaluación final:** evaluar el modelo seleccionado en test, analizar sus resultados y guardar el modelo junto con su preprocesado.
5. **API y automatización:** permitir ejecutar el flujo desde los datos hasta el modelo guardado y ofrecer predicciones mediante `/predict`, con `/health` para comprobar el estado del servicio.
6. **Entrega:** completar la documentación, recoger resultados y limitaciones, indicar las aportaciones de cada integrante y preparar la demostración.

Los notebooks servirán para explicar y mostrar el trabajo. El preprocesado y el entrenamiento compartirán notebook para reutilizar la misma separación de datos y evitar repetir la limpieza. Las matrices transformadas para comprobar el preprocesado no se utilizarán como entrada de la validación cruzada: cada pipeline ajustará sus transformaciones con la parte de entrenamiento de cada partición. Test se reservará para la evaluación final del modelo seleccionado.

Una vez definido el flujo, el código reutilizable se extraerá a módulos para ejecutar el mismo proceso automáticamente y utilizar el modelo desde la API.
