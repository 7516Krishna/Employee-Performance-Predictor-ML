from src.data_preprocessing import preprocess_data
from src.feature_engineering import feature_engineering

def test_pipeline():
    df = preprocess_data()
    df = feature_engineering(df)

    assert not df.empty
    assert "Performance" in df.columns