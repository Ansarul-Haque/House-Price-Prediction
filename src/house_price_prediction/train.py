import argparse
from pathlib import Path

import joblib
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

from .data import load_data, preprocess_data
from .model import build_model


def train_model(df):
    if "price" not in df.columns:
        raise ValueError("Dataset must contain a 'price' column.")

    X = df[["area", "bedrooms", "bathrooms"]]
    y = df["price"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = build_model()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    mse = mean_squared_error(y_test, predictions)
    r2 = r2_score(y_test, predictions)

    return model, X_test, y_test, predictions, mse, r2


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a house price prediction model")
    parser.add_argument("--data-path", default="data/housing.csv", help="Path to the housing CSV file")
    parser.add_argument("--model-path", default="model.joblib", help="Path to save the trained model")
    args = parser.parse_args()

    data_path = Path(args.data_path)
    model_path = Path(args.model_path)

    df = load_data(data_path)
    df = preprocess_data(df)

    model, _, _, _, mse, r2 = train_model(df)
    joblib.dump(model, model_path)

    print(f"Model saved to {model_path}")
    print(f"Test MSE: {mse:.4f}")
    print(f"Test R² Score: {r2:.4f}")


if __name__ == "__main__":
    main()
