from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import joblib
import os
from fastapi.responses import FileResponse

app = FastAPI()

# Enable CORS so frontend can access API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # You can restrict this to your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load trained model
model_path = r"C:\Users\yogan\Desktop\Heart\backend\heart_disease_model.pkl"
model = joblib.load(model_path)

# Input model (match your model columns exactly)
class HeartData(BaseModel):
    age: int
    sex: int
    chest_pain_type: int
    resting_blood_pressure: int
    cholestoral: int
    fasting_blood_sugar: int
    rest_ecg: int
    Max_heart_rate: int
    exercise_induced_angina: int
    oldpeak: float
    slope: int
    vessels_colored_by_flourosopy: int
    thalassemia: int

# Serve frontend HTML (optional)
@app.get("/")
def serve_frontend():
    return FileResponse(os.path.join("frontend", "index.html"))

# Prediction endpoint
@app.post("/predict")
def predict(data: HeartData):
    try:
        # Convert input to DataFrame matching model's expected columns
        input_df = pd.DataFrame([data.dict()])

        # Make prediction
        prediction = model.predict(input_df)[0]
        result = "Disease" if prediction == 1 else "No Disease"
        return {"prediction": result}

    except Exception as e:
        return {"detail": f"Prediction error: {str(e)}"}
