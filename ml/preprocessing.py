"""Preparación de las variables de las reservas para entrenamiento y predicción."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler


CATEGORICAL_COLUMNS = [
    "hotel", "arrival_date_month", "meal", "country", "market_segment",
    "distribution_channel", "reserved_room_type", "assigned_room_type",
    "deposit_type", "agent", "company", "customer_type",
]

NUMERICAL_COLUMNS = [
    "lead_time", "arrival_date_year", "arrival_date_week_number",
    "arrival_date_day_of_month", "stays_in_weekend_nights", "stays_in_week_nights",
    "adults", "children", "babies", "is_repeated_guest",
    "previous_cancellations", "previous_bookings_not_canceled", "booking_changes",
    "days_in_waiting_list", "adr", "required_car_parking_spaces",
    "total_of_special_requests", "has_agent", "has_company",
]

RARE_CATEGORY_COLUMNS = ["country", "agent", "company"]


def filter_training_rows(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.Series]:
    """Descartar reservas anómalas de entrenamiento y alinear sus etiquetas."""
    if not X.index.equals(y.index):
        raise ValueError("X e y deben tener los mismos índices y orden.")

    no_guests = (
        X["adults"].eq(0)
        & X["children"].fillna(0).eq(0)
        & X["babies"].eq(0)
    )
    extreme_guest_counts = X["children"].eq(10) | X["babies"].isin([9, 10])
    keep_rows = ~(no_guests | extreme_guest_counts)

    return X.loc[keep_rows].copy(), y.loc[keep_rows].copy()


def clean_booking_features(data: pd.DataFrame) -> pd.DataFrame:
    """Limpiar una copia con reglas fijas, sin aprender ni eliminar reservas."""
    cleaned = data.copy()

    # La imputación de este precio se hará después, dentro del pipeline.
    cleaned["adr"] = cleaned["adr"].mask(cleaned["adr"].lt(0))

    cleaned["children"] = cleaned["children"].fillna(0).astype(int)
    cleaned["country"] = cleaned["country"].fillna("Undefined")

    for column in ["agent", "company"]:
        # Registrar la presencia del identificador antes de rellenar nulos.
        cleaned[f"has_{column}"] = cleaned[column].notna().astype(int)

        # Son códigos categóricos: por ejemplo, 240.0 se convierte en "240".
        cleaned[column] = (
            cleaned[column]
            .astype("Int64")
            .astype("string")
            .fillna("Undefined")
        )

    return cleaned


def build_preprocessor(scale_numeric: bool = True) -> Pipeline:
    """Crear un pipeline nuevo que aprenderá sus estadísticas al llamar a fit."""
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    other_categorical_columns = [
        column for column in CATEGORICAL_COLUMNS
        if column not in RARE_CATEGORY_COLUMNS
    ]

    columns = ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(numeric_steps), NUMERICAL_COLUMNS),
            (
                "rare_categories",
                OneHotEncoder(
                    min_frequency=0.001,
                    handle_unknown="infrequent_if_exist",
                ),
                RARE_CATEGORY_COLUMNS,
            ),
            (
                "other_categories",
                OneHotEncoder(handle_unknown="ignore"),
                other_categorical_columns,
            ),
        ],
        # Solo las columnas enumeradas llegan al modelo: se excluyen la
        # variable objetivo y los campos que revelan el resultado final.
        remainder="drop",
    )

    return Pipeline(
        steps=[
            (
                "cleaner",
                FunctionTransformer(
                    clean_booking_features,
                    validate=False,
                ),
            ),
            ("columns", columns),
        ]
    )
