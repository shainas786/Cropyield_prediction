# model_utils.py
import pickle
import numpy as np

# Load trained model + preprocessor
try:
    dtr = pickle.load(open("dtr.pkl", "rb"))
    preprocessor = pickle.load(open("preprocessor.pkl", "rb"))
except Exception as e:
    raise RuntimeError(f"Error loading model files: {e}")

def predict_yield(Year, rainfall, pesticides, temp, Area, Item):
    """
    Uses saved model and preprocessor to predict crop yield.
    """

    features = np.array([[Year, rainfall, pesticides, temp, Area, Item]], dtype=object)
    transformed = preprocessor.transform(features)
    pred = dtr.predict(transformed)

    return float(pred[0])
