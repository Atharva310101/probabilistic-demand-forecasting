from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import lightgbm as lgb
import numpy as np
import os

app = FastAPI(
    title="Retail Pulse Probabilistic API", 
    description="Real-time risk-aware demand forecasting.",
    version="2.0"
)

# 1. Load All Three Quantile Models
models = {}
for q in [10, 50, 90]:
    path = f"data/outputs/lgbm_q{q}.txt"
    if os.path.exists(path):
        models[f"q{q}"] = lgb.Booster(model_file=path)
    else:
        print(f"Warning: Model {path} not found.")

class ForecastRequest(BaseModel):
    store_id: str
    item_id: str
    day_of_week: int
    month_sin: float
    month_cos: float
    lag_7: float
    lag_28: float
    rolling_mean_7: float
    rolling_mean_28: float
    rolling_std_28: float
    price_discount_ratio: float
    snap_CA: int

# 2. The Upgraded Business Response Schema
class ForecastResponse(BaseModel):
    store_id: str
    item_id: str
    conservative_estimate: int  # P10
    expected_sales: int         # P50
    safety_stock_max: int       # P90

@app.post("/predict", response_model=ForecastResponse)
def predict_sales(request: ForecastRequest):
    if len(models) < 3:
        raise HTTPException(status_code=500, detail="Models offline.")

    features = [
        request.day_of_week, request.month_sin, request.month_cos,
        request.lag_7, request.lag_28, request.rolling_mean_7,
        request.rolling_mean_28, request.rolling_std_28,
        request.price_discount_ratio, request.snap_CA
    ]
    input_data = np.array([features])

    # Run inference across all 3 risk profiles
    p10 = max(0, int(round(models["q10"].predict(input_data)[0])))
    p50 = max(0, int(round(models["q50"].predict(input_data)[0])))
    p90 = max(0, int(round(models["q90"].predict(input_data)[0])))

    return ForecastResponse(
        store_id=request.store_id,
        item_id=request.item_id,
        conservative_estimate=p10,
        expected_sales=p50,
        safety_stock_max=p90
    )