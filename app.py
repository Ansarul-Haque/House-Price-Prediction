from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR / "src"))

from house_price_prediction.data import load_data, preprocess_data
from house_price_prediction.train import train_model
from house_price_prediction.visualize import plot_actual_vs_predicted


def main() -> None:
    data_path = BASE_DIR / "data" / "housing.csv"
    plot_path = BASE_DIR / "plots" / "actual_vs_predicted.png"

    df = load_data(data_path)
    df = preprocess_data(df)

    model, X_test, y_test, predictions, mse, r2 = train_model(df)
    plot_actual_vs_predicted(y_test, predictions, plot_path)

    print(f"Data loaded from: {data_path}")
    print(f"Saved plot to: {plot_path}")
    print(f"Test MSE: {mse:.4f}")
    print(f"Test R² Score: {r2:.4f}")


if __name__ == "__main__":
    main()
