import os
from contextlib import asynccontextmanager

import numpy as np
import pandas as pd
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, FiniteFloat

from data import FEATURES
from model import load_model


@asynccontextmanager
async def lifespan(app: FastAPI):
    path = os.getenv("MODEL_PATH", "artifacts/model.pkl")
    app.state.pipeline = load_model(path)
    yield


app = FastAPI(lifespan=lifespan)


class Listing(BaseModel):
    model_config = ConfigDict(extra="forbid")

    room_type: str | None = None
    property_type: str | None = None
    neighbourhood_cleansed: str | None = None
    accommodates: FiniteFloat | None = None
    bedrooms: FiniteFloat | None = None
    bathrooms: FiniteFloat | None = None
    beds: FiniteFloat | None = None
    minimum_nights: FiniteFloat | None = None
    latitude: FiniteFloat | None = None
    longitude: FiniteFloat | None = None


@app.post("/predict")
def predict(listing: Listing, request: Request):
    row = {key: np.nan if value is None else value
           for key, value in listing.model_dump().items()}
    features = pd.DataFrame([row], columns=FEATURES)
    prediction = request.app.state.pipeline.predict(features)[0]
    return {"prediction": round(float(prediction), 2)}
