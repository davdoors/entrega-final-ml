"""Construcción y validación de redes Keras para comparar cancelaciones."""

import logging

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.metrics import accuracy_score
from tensorflow import keras


logger = logging.getLogger(__name__)

# Configuración seleccionada mediante los experimentos del notebook.
NEURAL_CONFIG = {"hidden_layers": (32, 32), "epochs": 20, "batch_size": 32}


class TrainingProgressLogger(keras.callbacks.Callback):
    """Mostrar avance por época sin llenar la terminal con cada lote."""

    def __init__(self, context):
        super().__init__()
        self.context = context

    def on_epoch_end(self, epoch, logs=None):
        current = epoch + 1
        total = self.params.get("epochs")
        if current == 1 or current % 5 == 0 or current == total:
            metrics = ", ".join(
                f"{name}={value:.4f}" for name, value in (logs or {}).items()
            )
            logger.info("%s | época %s/%s | %s", self.context, current, total, metrics)


def build_neural_model(input_size, hidden_layers):
    """Crear una red con una capa Dense por cada tamaño indicado."""
    model = keras.Sequential([keras.Input(shape=(input_size,))])
    for units in hidden_layers:
        model.add(keras.layers.Dense(units, activation="relu"))
    model.add(keras.layers.Dense(1, activation="sigmoid"))
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=[keras.metrics.BinaryAccuracy(name="accuracy", threshold=0.5)],
    )
    return model


def neural_input(matrix):
    """Convertir la salida del preprocesador a una matriz densa float32."""
    if sparse.issparse(matrix):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=np.float32)


def run_neural_experiment(
    X, y, preprocessor, cv, configurations, epochs=20, batch_size=256
):
    """Comparar las redes con validación y conservar resultados e historiales."""
    fold_scores = []
    epoch_history = []

    for hidden_layers in configurations:
        for fold, (train_indices, validation_indices) in enumerate(
            cv.split(X, y), start=1
        ):
            context = f"Red {hidden_layers}, partición {fold}/{cv.get_n_splits()}"
            logger.info("%s: ajuste del preprocesador y entrenamiento.", context)
            keras.backend.clear_session()
            keras.utils.set_random_seed(42 + fold)

            # Cada partición aprende su propio preprocesamiento y sus pesos.
            fold_preprocessor = clone(preprocessor)
            X_fold_train = neural_input(fold_preprocessor.fit_transform(
                X.iloc[train_indices]
            ))
            X_fold_validation = neural_input(fold_preprocessor.transform(
                X.iloc[validation_indices]
            ))
            y_fold_train = y.iloc[train_indices].to_numpy(dtype=np.float32)
            y_fold_validation = y.iloc[validation_indices].to_numpy()

            model = build_neural_model(X_fold_train.shape[1], hidden_layers)
            history = model.fit(
                X_fold_train, y_fold_train,
                validation_data=(X_fold_validation, y_fold_validation),
                epochs=epochs, batch_size=batch_size, verbose=0,
                callbacks=[TrainingProgressLogger(context)],
            ).history

            for epoch in range(epochs):
                epoch_history.append({
                    "Configuración": str(hidden_layers),
                    "Partición": fold,
                    "Época": epoch + 1,
                    "Training loss": history["loss"][epoch],
                    "Validation loss": history["val_loss"][epoch],
                    "Training accuracy": history["accuracy"][epoch],
                    "Validation accuracy": history["val_accuracy"][epoch],
                })

            # La selección usa el accuracy al terminar la última época.
            train_predictions = (
                model.predict(X_fold_train, verbose=0).ravel() >= 0.5
            ).astype(int)
            validation_predictions = (
                model.predict(X_fold_validation, verbose=0).ravel() >= 0.5
            ).astype(int)
            fold_scores.append({
                "Configuración": str(hidden_layers),
                "Partición": fold,
                "Entrenamiento": accuracy_score(y_fold_train, train_predictions),
                "Validación": accuracy_score(y_fold_validation, validation_predictions),
            })
            logger.info(
                "%s terminada: accuracy de validación %.4f.",
                context, fold_scores[-1]["Validación"],
            )

    fold_results = pd.DataFrame(fold_scores)
    results = (
        fold_results.groupby("Configuración", sort=False)
        .agg(
            mean_train_score=("Entrenamiento", "mean"),
            mean_test_score=("Validación", "mean"),
            std_test_score=("Validación", lambda values: np.std(values, ddof=0)),
        )
        .reset_index()
    )
    results["rank_test_score"] = (
        results["mean_test_score"].rank(ascending=False, method="min").astype(int)
    )
    best_index = results["mean_test_score"].idxmax()
    return {
        "results": results,
        "fold_results": fold_results,
        "history": pd.DataFrame(epoch_history),
        "best_layers": configurations[best_index],
        "best_score": float(results.loc[best_index, "mean_test_score"]),
        "epochs": epochs,
        "batch_size": batch_size,
    }


class NeuralClassifier(ClassifierMixin, BaseEstimator):
    """Adaptar una red Keras al fit, predict y predict_proba del pipeline.

    Conserva el modelo entrenado y convierte su salida en probabilidades
    para las clases 0 y 1, con el mismo umbral que el notebook.
    """

    def __init__(self, hidden_layers, epochs, batch_size):
        self.hidden_layers = hidden_layers
        self.epochs = epochs
        self.batch_size = batch_size

    def fit(self, X, y):
        logger.info(
            "Red neuronal: reajuste con todo entrenamiento; capas %s, %s épocas, lotes de %s.",
            self.hidden_layers, self.epochs, self.batch_size,
        )
        keras.backend.clear_session()
        keras.utils.set_random_seed(42)
        X = neural_input(X)
        self.model_ = build_neural_model(X.shape[1], self.hidden_layers)
        self.model_.fit(
            X, np.asarray(y, dtype=np.float32),
            epochs=self.epochs, batch_size=self.batch_size, verbose=0,
            callbacks=[TrainingProgressLogger("Red neuronal, reajuste final")],
        )
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]
        logger.info("Red neuronal: reajuste final terminado.")
        return self

    def predict_proba(self, X):
        probabilities = self.model_.predict(neural_input(X), verbose=0).ravel()
        return np.column_stack([1 - probabilities, probabilities])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
