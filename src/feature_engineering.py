import pandas as pd

def feature_engineering(df):
    df = pd.get_dummies(df, columns=["Department"], drop_first=True)
    return df