import logging

from fastapi import FastAPI

from api.routers import predictions, training


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

app = FastAPI(title="Hotel Booking Cancellation API")
app.include_router(training.router)
app.include_router(predictions.router)
