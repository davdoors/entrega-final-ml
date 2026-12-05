"""Datos de entrada y respuesta para predecir la cancelación de una reserva."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class PredictionRequest(BaseModel):
    """Variables originales; los indicadores y la limpieza los calcula el pipeline."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    hotel: str = Field(min_length=1)
    lead_time: int = Field(ge=0)
    arrival_date_year: int = Field(gt=0)
    arrival_date_month: str = Field(min_length=1)
    arrival_date_week_number: int = Field(ge=1, le=53)
    arrival_date_day_of_month: int = Field(ge=1, le=31)
    stays_in_weekend_nights: int = Field(ge=0)
    stays_in_week_nights: int = Field(ge=0)
    adults: int = Field(ge=0)
    children: int | None = Field(default=None, ge=0)
    babies: int = Field(ge=0)
    meal: str = Field(min_length=1)
    country: str | None = Field(default=None, min_length=1)
    market_segment: str = Field(min_length=1)
    distribution_channel: str = Field(min_length=1)
    is_repeated_guest: Literal[0, 1]
    previous_cancellations: int = Field(ge=0)
    previous_bookings_not_canceled: int = Field(ge=0)
    reserved_room_type: str = Field(min_length=1)
    assigned_room_type: str = Field(min_length=1)
    booking_changes: int = Field(ge=0)
    deposit_type: str = Field(min_length=1)
    agent: int | None = Field(default=None, ge=0)
    company: int | None = Field(default=None, ge=0)
    days_in_waiting_list: int = Field(ge=0)
    customer_type: str = Field(min_length=1)
    # Los precios negativos se tratan como desconocidos en la limpieza común.
    adr: float | None = None
    required_car_parking_spaces: int = Field(ge=0)
    total_of_special_requests: int = Field(ge=0)


class PredictionResponse(BaseModel):
    """Clase predicha: 1 indica cancelación y 0 indica que no se cancela."""

    prediction: Literal[0, 1]
    cancellation_probability: float = Field(ge=0, le=1)
