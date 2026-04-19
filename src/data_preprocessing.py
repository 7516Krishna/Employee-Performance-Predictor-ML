import pandas as pd
import numpy as np
from src.config import PROCESSED_DATA_PATH

def generate_synthetic_data(n=500):
    np.random.seed(42)

    df = pd.DataFrame({
        "Age": np.random.randint(22, 60, n),
        "Experience": np.random.randint(1, 20, n),
        "Salary": np.random.randint(20000, 100000, n),
        "Training_Hours": np.random.randint(5, 100, n),
        "Department": np.random.choice(["HR", "IT", "Sales", "Finance"], n)
    })

    # Target creation logic
    df["Performance"] = (
        (df["Experience"] * 2 +
         df["Training_Hours"] * 0.5 +
         df["Salary"] * 0.0001) > 50
    ).astype(int)

    return df


def preprocess_data():
    df = generate_synthetic_data()

    # Handle missing values
    df.fillna(df.mean(numeric_only=True), inplace=True)

    df.to_csv(PROCESSED_DATA_PATH, index=False)

    return df