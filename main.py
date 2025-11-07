from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pandas as pd
import pickle
import numpy as np

# =====================================================
# STEP 1 — Initialize App
# =====================================================
app = FastAPI(title="Future Item Prediction API (Top 5 Recommender)")

# =====================================================
# STEP 2 — Enable CORS
# =====================================================
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # adjust for your frontend domain if needed
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =====================================================
# STEP 3 — Load Trained Model
# =====================================================
with open("future_item_predictor.pkl", "rb") as f:
    model, le = pickle.load(f)

# =====================================================
# STEP 4 — Define Input Schema
# =====================================================
class ItemInput(BaseModel):
    hour: int
    day_of_week: int
    month: int

# =====================================================
# STEP 5 — API Routes
# =====================================================
@app.get("/")
def home():
    return {"message": "Welcome to the Future Item Prediction API 🚀"}

@app.post("/predict")
def predict_top_items(data: ItemInput):
    # Convert input to DataFrame
    x_new = pd.DataFrame([[data.hour, data.day_of_week, data.month]],
                         columns=["hour", "day_of_week", "month"])
    
    # Predict probabilities for each class
    probs = model.predict_proba(x_new)[0]
    
    # Get top 5 indices sorted by probability
    top5_idx = np.argsort(probs)[::-1][:5]
    
    # Get corresponding item names & their probabilities
    top5_items = le.inverse_transform(top5_idx)
    top5_probs = probs[top5_idx]
    
    # Combine results
    top5_results = [
        {"item": item, "probability": round(float(prob), 4)}
        for item, prob in zip(top5_items, top5_probs)
    ]
    
    return {
        "input": {"hour": data.hour, "day_of_week": data.day_of_week, "month": data.month},
        "top_5_predictions": top5_results
    }

