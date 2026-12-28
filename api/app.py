from pathlib import Path
from typing import Literal
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="API PM2.5 Beijing")
model = mlflow.sklearn.load_model(str(Path(__file__).parent / "model"))

class Mesure(BaseModel):
    TEMP: float
    PRES: float
    DEWP: float
    RAIN: float = Field(ge=0)
    WSPM: float = Field(ge=0)
    wd: Literal["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
                "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
    hour: int = Field(ge=0, le=23)
    month: int = Field(ge=1, le=12)
    station: Literal["Aotizhongxin", "Changping", "Dingling", "Dongsi",
                     "Guanyuan", "Gucheng", "Huairou", "Nongzhanguan",
                     "Shunyi", "Tiantan", "Wanliu", "Wanshouxigong"]

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(m: Mesure):
    X = pd.get_dummies(pd.DataFrame([m.model_dump()]))
    X = X.reindex(columns=model.feature_names_in_, fill_value=0)
    return {"pm25": round(float(model.predict(X)[0]), 1)}