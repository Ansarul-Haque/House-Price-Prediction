import pandas as pd


def load_data(csv_path: str) -> pd.DataFrame:
    """Load housing dataset from a CSV file."""
    return pd.read_csv(csv_path)


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess the housing dataset for model training."""
    df = df.copy()
    df = df.dropna()

    required_columns = ["area", "bedrooms", "bathrooms", "price"]
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    return df[required_columns]
