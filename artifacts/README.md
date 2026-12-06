# Archivos generados por el entrenamiento

Esta carpeta contiene los resultados del entrenamiento, las métricas de evaluación y los gráficos del modelo ganador.

El archivo `model.joblib` guarda el modelo entrenado junto con su preprocesamiento. Su tamaño supera los 230 MB y GitHub rechazó el push porque excede el límite de 100 MiB por archivo.

Por ese motivo, retiramos el modelo del seguimiento de Git y lo añadimos a `.gitignore`. Esto no elimina la copia local: el archivo sigue disponible en el equipo donde se ha entrenado, pero no se descarga al clonar el repositorio.

Para generarlo de nuevo, arranca la API y ejecuta **`POST /train`** desde Swagger. El flujo guardará aquí el modelo ganador, actualizará `training_results.json` y generará `confusion_matrix.png` y `roc_curve.png`.

Las métricas y los gráficos sí se conservan en el repositorio para consultar los resultados sin repetir el entrenamiento.
