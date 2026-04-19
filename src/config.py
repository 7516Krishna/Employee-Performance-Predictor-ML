import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_DATA_PATH = os.path.join(BASE_DIR, "data", "raw", "employee_data.csv")
PROCESSED_DATA_PATH = os.path.join(BASE_DIR, "data", "processed", "cleaned_data.csv")

MODEL_PATH = os.path.join(BASE_DIR, "models", "performance_model.pkl")

PREDICTION_PATH = os.path.join(BASE_DIR, "outputs", "predictions.csv")
METRICS_PATH = os.path.join(BASE_DIR, "outputs", "metrics.txt")

IMAGE_PATH = os.path.join(BASE_DIR, "images")