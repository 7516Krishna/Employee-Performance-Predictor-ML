import pandas as pd
import joblib
from src.config import MODEL_PATH, PREDICTION_PATH

def predict(df):
    model = joblib.load(MODEL_PATH)

    X = df.drop("Performance", axis=1, errors="ignore")

    predictions = model.predict(X)

    df["Predicted_Performance"] = predictions

    df.to_csv(PREDICTION_PATH, index=False)

    return df