from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import joblib

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
model = joblib.load("modelo_xgboost_final.pkl")

class FlightInput(BaseModel):
    month: int
    day_of_month: int
    day_of_week: int
    op_unique_carrier: str
    origin: str
    dest: str
    crs_dep_time: int
    crs_arr_time: int
    distance: float
    crs_elapsed_time: float

@app.get("/")
def home():
    return {"message": "Flight Delay API Running"}

@app.post("/predict")
def predict(data: FlightInput):

    df = pd.DataFrame([data.dict()])

    df["dep_hour"] = (df["crs_dep_time"] // 100).astype(int)
    df["arr_hour"] = (df["crs_arr_time"] // 100).astype(int)

    df["dep_minute"] = (df["crs_dep_time"] % 100).astype(int)
    df["arr_minute"] = (df["crs_arr_time"] % 100).astype(int)

    df["dep_time_minutes"] = df["dep_hour"] * 60 + df["dep_minute"]
    df["arr_time_minutes"] = df["arr_hour"] * 60 + df["arr_minute"]

    df["is_weekend"] = (df["day_of_week"] >= 6).astype(int)
    df["is_month_start"] = (df["day_of_month"] <= 5).astype(int)
    df["is_month_end"] = (df["day_of_month"] >= 25).astype(int)
    df["is_peak_month"] = df["month"].isin([6,7,8,11,12]).astype(int)
    df["is_night_flight"] = (df["dep_hour"] >= 20).astype(int)

    df["route"] = df["origin"] + "_" + df["dest"]

    df["route_frequency"] = 1
    df["carrier_frequency"] = 1

    df["dep_time_block"] = pd.cut(
        df["dep_hour"],
        bins=[-1,5,11,16,20,23],
        labels=["madrugada","mañana","tarde","noche","muy_noche"]
    ).astype(str)

    df["distance_group"] = pd.cut(
        df["distance"],
        bins=[0,500,1000,2000,4000,10000],
        labels=["corta","media","larga","muy_larga","extrema"]
    ).astype(str)

    df["elapsed_group"] = pd.cut(
        df["crs_elapsed_time"],
        bins=[0,60,120,180,300,1000],
        labels=["muy_corto","corto","medio","largo","muy_largo"]
    ).astype(str)

    probability = model.predict_proba(df)[0][1]

    return {
        "delay_probability": round(float(probability),4),
        "prediction": "Delayed" if probability > 0.5 else "On Time"
    }