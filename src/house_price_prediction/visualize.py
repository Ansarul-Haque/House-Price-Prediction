from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns


def plot_actual_vs_predicted(y_test, predictions, save_path: Path, show: bool = False) -> None:
    """Create a scatter plot showing actual vs predicted prices."""
    save_path.parent.mkdir(parents=True, exist_ok=True)

    sns.set_style("whitegrid")
    plt.figure(figsize=(8, 6), facecolor="white")
    sns.scatterplot(x=y_test, y=predictions, color="blue", edgecolor="white", s=80)

    min_val = min(y_test.min(), predictions.min())
    max_val = max(y_test.max(), predictions.max())
    plt.plot([min_val, max_val], [min_val, max_val], color="red", linestyle="--")

    plt.xlabel("Actual Price")
    plt.ylabel("Predicted Price")
    plt.title("Actual vs Predicted House Prices")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, facecolor="white", transparent=False)

    if show:
        plt.show()

    plt.close()
