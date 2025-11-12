from fastapi import FastAPI
from pydantic import BaseModel
import numpy as np
from app.model_loader import load_model

app = FastAPI(title="Iris Classifier API")

# Lazy loading
model = None

class IrisInput(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


@app.on_event("startup")
def load_model_on_startup():
    """Load the model when the app starts (not during import)."""
    global model
    model = load_model("/app/mlruns/0/models/m-50d40d00b8ca42b48768943ed2753d46/artifacts/model.pkl")

    print("✅ Model loaded successfully!")


@app.post("/predict")
def predict_iris(data: IrisInput):
    if model is None:
        return {"error": "Model not loaded"}
    input_data = np.array(
        [[data.sepal_length, data.sepal_width, data.petal_length, data.petal_width]]
    )
    pred = model.predict(input_data)[0]
    return {"predicted_class": int(pred)}
