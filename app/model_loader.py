import pickle
import mlflow
import os

def load_model(model_uri):
    if os.path.exists(model_uri):
        with open(model_uri, "rb") as f:
            model = pickle.load(f)
        print("✅ Model loaded from direct path")
    else:
        print("⚠️ Path not found, trying mlflow.sklearn.load_model()")
        model = mlflow.sklearn.load_model(model_uri)
    return model
