from fastapi import FastAPI

from api.routers import predictions, training


app = FastAPI(title="Hotel Booking Cancellation API")
app.include_router(training.router)
app.include_router(predictions.router)
