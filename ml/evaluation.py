"""Evaluación en test del modelo seleccionado mediante validación."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline


def evaluate_model(
    pipeline: Pipeline, X_test: pd.DataFrame, y_test: pd.Series
) -> dict[str, float]:
    """Calcular métricas del ganador sin entrenar ni modificar su configuración.

    La clase positiva es la cancelación (1). Precision, recall y F1 utilizan
    las clases predichas; ROC-AUC utiliza la probabilidad de cancelación.
    """
    predictions = pipeline.predict(X_test)

    # Localizar la clase 1 sin depender del orden de las columnas de probabilidad.
    positive_column = np.flatnonzero(pipeline.classes_ == 1).item()
    probabilities = pipeline.predict_proba(X_test)[:, positive_column]

    return {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
    }


def save_evaluation_plots(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    artifacts_dir: str | Path,
) -> dict[str, Path]:
    """Guardar la matriz de confusión y la curva ROC del ganador en test.

    No ajusta el modelo ni selecciona umbrales. Si los gráficos ya existen,
    se sustituyen por los resultados del modelo recibido.
    """
    predictions = pipeline.predict(X_test)
    positive_column = np.flatnonzero(pipeline.classes_ == 1).item()
    probabilities = pipeline.predict_proba(X_test)[:, positive_column]

    output_dir = Path(artifacts_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    confusion_path = output_dir / "confusion_matrix.png"
    roc_path = output_dir / "roc_curve.png"

    # Figuras independientes, sin abrir ventanas en el servidor de la API.
    confusion_figure = Figure(figsize=(7, 5), layout="constrained")
    confusion_axis = confusion_figure.subplots()
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        labels=[0, 1],
        display_labels=["No cancela (0)", "Cancela (1)"],
        cmap="Blues",
        colorbar=False,
        values_format="d",
        im_kw={"vmin": 0},
        ax=confusion_axis,
    )
    confusion_axis.set(
        title="Matriz de confusión del ganador en test",
        xlabel="Predicción",
        ylabel="Resultado real",
    )
    confusion_figure.savefig(confusion_path, dpi=150)

    roc_figure = Figure(figsize=(7, 5), layout="constrained")
    roc_axis = roc_figure.subplots()
    RocCurveDisplay.from_predictions(
        y_test,
        probabilities,
        pos_label=1,
        name="Modelo ganador",
        plot_chance_level=True,
        ax=roc_axis,
    )
    roc_axis.set(
        title="Curva ROC del ganador en test",
        xlabel="Tasa de falsos positivos",
        ylabel="Tasa de verdaderos positivos",
    )
    roc_figure.savefig(roc_path, dpi=150)

    return {"confusion_matrix": confusion_path, "roc_curve": roc_path}
