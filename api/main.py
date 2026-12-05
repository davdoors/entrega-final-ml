from fastapi import FastAPI

from api.routers import training


app = FastAPI(title="Hotel Booking Cancellation API")
app.include_router(training.router)
