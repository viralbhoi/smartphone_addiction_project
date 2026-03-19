from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI(title="Smartphone Addiction Predictor")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_methods=["*"],
    allow_headers=["*"],
)

model_pipeline = joblib.load('models/addiction_model.pkl')

class UserData(BaseModel):
    age: int
    gender: str
    daily_screen_time_hours: float
    social_media_hours: float
    gaming_hours: float
    work_study_hours: float
    sleep_hours: float
    notifications_per_day: int
    app_opens_per_day: int
    weekend_screen_time: float
    stress_level: str
    academic_work_impact: str

@app.post("/predict")
def predict_addiction(data: UserData):
    input_df = pd.DataFrame([data.dict()])
    
    prediction = model_pipeline.predict(input_df)[0]
    probability = model_pipeline.predict_proba(input_df)[0][1] 
    
    return {
        "is_addicted": bool(prediction),
        "addiction_probability": round(probability * 100, 2),
        "message": "High risk of addiction" if prediction == 1 else "Healthy usage levels"
    }

@app.get("/stats")
def get_global_stats():
    return {
        "overall": {"avg_screen_time": 7.50, "avg_social_media": 3.27, "avg_sleep": 6.74},
        "addicted_users": {"avg_screen_time": 8.47, "avg_social_media": 3.70},
        "healthy_users": {"avg_screen_time": 5.16, "avg_social_media": 2.25}
    }

@app.get("/")
def serve_frontend():
    return FileResponse("static/index.html")