from src.data_preprocessing import preprocess_data
from src.feature_engineering import feature_engineering
from src.train_model import train_model
from src.evaluate_model import evaluate_model
from src.predict import predict

def main():
    print("🚀 Starting Employee Performance Predictor...")

    df = preprocess_data()
    print("✅ Data created")

    df = feature_engineering(df)
    print("✅ Features engineered")

    model, X_test, y_test = train_model(df)
    print("✅ Model trained")

    acc = evaluate_model(model, X_test, y_test)
    print(f"✅ Accuracy: {acc}")

    predict(df)
    print("✅ Predictions saved")

    print("🎯 Project completed successfully!")

if __name__ == "__main__":
    main()