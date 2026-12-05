"""Carga de datos y entrenamiento de modelos de cancelación de reservas."""

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from ml.evaluation import evaluate_model, save_evaluation_plots
from ml.preprocessing import build_preprocessor, filter_training_rows
from ml.prediction import save_prediction_examples


def load_training_data(
    data_path: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Devolver X_train, X_test, y_train e y_test sin transformar las variables.

    Test se reserva para evaluar el modelo seleccionado tras comparar los
    cinco algoritmos y no se filtra. El pipeline realiza la limpieza y las
    transformaciones dentro de cada partición de entrenamiento.
    """
    data = pd.read_csv(data_path)

    # Separar la respuesta y excluir los campos que revelan el resultado.
    X = data.drop(
        columns=["is_canceled", "reservation_status", "reservation_status_date"]
    )
    y = data["is_canceled"]

    # Mantener la proporción de cancelaciones en ambos conjuntos.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    # Eliminar registros anómalos únicamente del entrenamiento.
    X_train, y_train = filter_training_rows(X_train, y_train)

    return X_train, X_test, y_train, y_test


def _train_grid_model(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    model: BaseEstimator,
    model_name: str,
    param_grid: dict[str, list[Any]],
    scale_numeric: bool,
) -> tuple[Pipeline, dict[str, Any]]:
    """Ajustar un candidato con preprocesamiento dentro de cada partición."""
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=scale_numeric)),
            ("model", model),
        ]
    )
    search = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring="accuracy",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=42),
        n_jobs=-1,
        return_train_score=True,
        refit=True,
    )
    search.fit(X_train, y_train)

    # Conservar todas las configuraciones en tipos compatibles con JSON.
    results = search.cv_results_
    candidates = [
        {
            **{name.removeprefix("model__"): value for name, value in params.items()},
            "mean_train_accuracy": float(results["mean_train_score"][index]),
            "mean_validation_accuracy": float(results["mean_test_score"][index]),
            "std_validation_accuracy": float(results["std_test_score"][index]),
            "rank": int(results["rank_test_score"][index]),
        }
        for index, params in enumerate(results["params"])
    ]
    summary = {
        "model": model_name,
        "metric": "accuracy",
        "cv_splits": 5,
        "training_rows": len(X_train),
        "best_params": dict(search.best_params_),
        "best_validation_accuracy": float(search.best_score_),
        "candidates": candidates,
    }
    return search.best_estimator_, summary


def train_logistic_model(
    X_train: pd.DataFrame, y_train: pd.Series
) -> tuple[Pipeline, dict[str, Any]]:
    """Ajustar regresión logística con los valores de C del notebook."""
    return _train_grid_model(
        X_train, y_train,
        model=LogisticRegression(max_iter=2000, random_state=42),
        model_name="logistic_regression",
        param_grid={"model__C": [0.1, 1, 10]},
        scale_numeric=True,
    )


def train_tree_model(
    X_train: pd.DataFrame, y_train: pd.Series
) -> tuple[Pipeline, dict[str, Any]]:
    """Ajustar el árbol con las profundidades del notebook."""
    return _train_grid_model(
        X_train, y_train,
        model=DecisionTreeClassifier(random_state=42),
        model_name="decision_tree",
        param_grid={"model__max_depth": [1, 3, 5, 10, None]},
        scale_numeric=False,
    )


def train_forest_model(
    X_train: pd.DataFrame, y_train: pd.Series
) -> tuple[Pipeline, dict[str, Any]]:
    """Comparar profundidad y mínimo por hoja con 100 árboles, como en el notebook."""
    return _train_grid_model(
        X_train, y_train,
        model=RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=1),
        model_name="random_forest",
        param_grid={
            "model__max_depth": [20, None],
            "model__min_samples_leaf": [1, 5, 10],
        },
        scale_numeric=False,
    )


def train_boosting_model(
    X_train: pd.DataFrame, y_train: pd.Series
) -> tuple[Pipeline, dict[str, Any]]:
    """Comparar XGBoost con las cantidades de árboles y profundidades del notebook."""
    return _train_grid_model(
        X_train, y_train,
        model=XGBClassifier(
            objective="binary:logistic", learning_rate=0.1,
            tree_method="hist", random_state=42, n_jobs=1,
        ),
        model_name="xgboost",
        param_grid={"model__n_estimators": [100, 200], "model__max_depth": [3, 6]},
        scale_numeric=False,
    )


def train_neural_model(
    X_train: pd.DataFrame, y_train: pd.Series
) -> tuple[Pipeline, dict[str, Any]]:
    """Comparar las tres pruebas neuronales y reajustar la mejor configuración."""
    # TensorFlow se carga al entrenar, no al importar o arrancar la API.
    from ml.neural import NEURAL_EXPERIMENTS, NeuralClassifier, run_neural_experiment

    candidates = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for experiment in NEURAL_EXPERIMENTS:
        result = run_neural_experiment(
            X_train, y_train, build_preprocessor(scale_numeric=True), cv,
            **experiment,
        )
        for layers, row in zip(
            experiment["configurations"], result["results"].to_dict("records")
        ):
            candidates.append({
                "hidden_layers": list(layers),
                "epochs": experiment["epochs"],
                "batch_size": experiment["batch_size"],
                "mean_train_accuracy": float(row["mean_train_score"]),
                "mean_validation_accuracy": float(row["mean_test_score"]),
                "std_validation_accuracy": float(row["std_test_score"]),
            })

    winner = max(candidates, key=lambda row: row["mean_validation_accuracy"])
    for candidate in candidates:
        candidate["rank"] = 1 + sum(
            other["mean_validation_accuracy"] > candidate["mean_validation_accuracy"]
            for other in candidates
        )
    pipeline = Pipeline([
        ("preprocessor", build_preprocessor(scale_numeric=True)),
        ("model", NeuralClassifier(
            hidden_layers=tuple(winner["hidden_layers"]),
            epochs=winner["epochs"], batch_size=winner["batch_size"],
        )),
    ])
    pipeline.fit(X_train, y_train)
    summary = {
        "model": "neural_network",
        "metric": "accuracy",
        "cv_splits": cv.n_splits,
        "training_rows": len(X_train),
        "best_params": {
            "hidden_layers": str(tuple(winner["hidden_layers"])),
            "epochs": winner["epochs"],
            "batch_size": winner["batch_size"],
        },
        "best_validation_accuracy": winner["mean_validation_accuracy"],
        "candidates": candidates,
    }
    return pipeline, summary


def select_best_model(
    trained_models: list[tuple[Pipeline, dict[str, Any]]],
) -> tuple[Pipeline, dict[str, Any]]:
    """Elegir el mayor accuracy de validación; en empate conservar el primero.

    Los candidatos deben usar las mismas filas y particiones de validación.
    La selección no recibe ni utiliza el conjunto de test.
    """
    if not trained_models:
        raise ValueError("Se necesita al menos un modelo para seleccionar.")
    if any(summary["metric"] != "accuracy" for _, summary in trained_models):
        raise ValueError("Todos los modelos deben compararse mediante accuracy.")

    return max(
        trained_models,
        key=lambda candidate: candidate[1]["best_validation_accuracy"],
    )


def save_training_artifacts(
    pipeline: Pipeline,
    summary: dict[str, Any],
    artifacts_dir: str | Path,
) -> dict[str, Path]:
    """Guardar el pipeline completo y el resumen; devolver las rutas generadas.

    Si ya existen archivos con estos nombres, se sustituyen por los del
    entrenamiento recibido. Esta función no entrena ni evalúa el modelo.
    """
    # Validar el resumen antes de escribir archivos, sin permitir NaN o infinito.
    summary_json = json.dumps(
        summary, ensure_ascii=False, indent=2, allow_nan=False
    )

    output_dir = Path(artifacts_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / "model.joblib"
    results_path = output_dir / "training_results.json"

    # Incluir el preprocesamiento aprendido para reutilizarlo al predecir.
    joblib.dump(pipeline, model_path)
    results_path.write_text(summary_json + "\n", encoding="utf-8")

    return {"model": model_path, "training_results": results_path}


def run_training(
    data_path: str | Path,
    artifacts_dir: str | Path,
    prediction_examples_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Comparar los cinco algoritmos, evaluar al ganador en test y guardarlo.

    La selección utiliza únicamente el accuracy de validación cruzada.
    Antes de evaluar, se retiran 50 reservas de test para ejemplos de predicción.
    El resto mide el rendimiento del ganador y genera los gráficos, sin cambiar
    la configuración elegida.
    """
    X_train, X_test, y_train, y_test = load_training_data(data_path)
    trained_models = [
        train_logistic_model(X_train, y_train),
        train_tree_model(X_train, y_train),
        train_forest_model(X_train, y_train),
        train_boosting_model(X_train, y_train),
        train_neural_model(X_train, y_train),
    ]
    pipeline, winner_summary = select_best_model(trained_models)
    if prediction_examples_dir is None:
        prediction_examples_dir = Path(__file__).resolve().parent.parent / "examples" / "predictions"
    original_test_rows = len(X_test)
    X_test, y_test = save_prediction_examples(X_test, y_test, prediction_examples_dir)
    test_metrics = evaluate_model(pipeline, X_test, y_test)
    plot_paths = save_evaluation_plots(pipeline, X_test, y_test, artifacts_dir)
    summary = {
        **winner_summary,
        "selection_rule": "highest_mean_validation_accuracy_first_on_tie",
        "comparison": [result for _, result in trained_models],
        "test_rows": len(X_test),
        "prediction_example_rows": original_test_rows - len(X_test),
        "test_metrics": test_metrics,
        "evaluation_plots": {name: str(path) for name, path in plot_paths.items()},
    }
    paths = save_training_artifacts(pipeline, summary, artifacts_dir)
    paths.update(plot_paths)

    # Las rutas se convierten a texto para poder incluirlas en la respuesta HTTP.
    return {
        **summary,
        "artifacts": {name: str(path) for name, path in paths.items()},
    }
