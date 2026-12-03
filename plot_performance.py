
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from ultralytics import YOLO

# ============================================================
# Construction Inspection - Actual YOLO Performance Evaluation
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = (
    BASE_DIR / "runs" / "detect" / "outputs"
    / "construction_yolo" / "weights" / "best.pt"
)

TRAINING_CSV = (
    BASE_DIR / "runs" / "detect" / "outputs"
    / "construction_yolo" / "results.csv"
)

DATA_YAML = BASE_DIR / "datasets" / "data.yaml"

OUTPUT_DIR = BASE_DIR / "performance_plots"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams["figure.figsize"] = (9, 5)
plt.rcParams["axes.grid"] = True


def find_column(df, candidates):
    """Find a column despite spaces or capitalization differences."""
    for col in df.columns:
        if col.strip().lower() in [x.lower() for x in candidates]:
            return col
    return None


def plot_training_history():
    """Plot real training metrics from YOLO's results.csv."""

    if not TRAINING_CSV.exists():
        print("Training history not found:", TRAINING_CSV)
        return

    df = pd.read_csv(TRAINING_CSV)
    df.columns = [c.strip() for c in df.columns]
    df = df.dropna(how="all")

    if df.empty:
        print("Training history CSV is empty.")
        return

    epoch_col = find_column(df, ["epoch"])
    epochs = (
        pd.to_numeric(df[epoch_col], errors="coerce")
        if epoch_col else np.arange(1, len(df) + 1)
    )

    # 1. Precision, Recall and mAP curves
    metrics = {
        "Precision": ["metrics/precision(B)", "metrics/precision"],
        "Recall": ["metrics/recall(B)", "metrics/recall"],
        "mAP@50": ["metrics/mAP50(B)", "metrics/mAP50"],
        "mAP@50-95": ["metrics/mAP50-95(B)", "metrics/mAP50-95"],
    }

    plt.figure()
    count = 0

    for label, candidates in metrics.items():
        col = find_column(df, candidates)
        if col:
            plt.plot(epochs, pd.to_numeric(df[col], errors="coerce"),
                     label=label)
            count += 1

    if count:
        plt.title("YOLO Training History: Detection Metrics")
        plt.xlabel("Epoch")
        plt.ylabel("Metric Score")
        plt.ylim(0, 1.05)
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "training_metrics.png", dpi=300)
    plt.close()

    # 2. Training and validation losses
    loss_candidates = {
        "Training Box Loss": ["train/box_loss"],
        "Validation Box Loss": ["val/box_loss"],
        "Training Classification Loss": ["train/cls_loss"],
        "Validation Classification Loss": ["val/cls_loss"],
        "Training DFL Loss": ["train/dfl_loss"],
        "Validation DFL Loss": ["val/dfl_loss"],
    }

    plt.figure()
    count = 0

    for label, candidates in loss_candidates.items():
        col = find_column(df, candidates)
        if col:
            plt.plot(epochs, pd.to_numeric(df[col], errors="coerce"),
                     label=label)
            count += 1

    if count:
        plt.title("YOLO Training and Validation Loss")
        plt.xlabel("Epoch")
        plt.ylabel("Loss")
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / "training_loss.png", dpi=300)
    plt.close()

    print("Training-history plots saved.")


def evaluate_saved_model():
    """Evaluate best.pt on the configured validation split."""

    for path in [MODEL_PATH, DATA_YAML]:
        if not path.exists():
            raise FileNotFoundError(f"Required file not found: {path}")

    print("\nLoading trained model:")
    print(MODEL_PATH)

    model = YOLO(str(MODEL_PATH))

    print("\nRunning fresh evaluation on the VALIDATION split...")
    results = model.val(
        data=str(DATA_YAML),
        split="val",
        plots=True,
        project=str(OUTPUT_DIR),
        name="validation",
        exist_ok=True
    )

    # These values are calculated from this evaluation.
    box = results.box

    measured = {
        "Precision": float(box.mp),
        "Recall": float(box.mr),
        "mAP@50": float(box.map50),
        "mAP@50-95": float(box.map),
    }

    print("\nACTUAL VALIDATION METRICS")
    print("=" * 42)
    for name, value in measured.items():
        print(f"{name:15s}: {value:.4f} ({value * 100:.2f}%)")

    # Save measured values for the project report.
    metrics_df = pd.DataFrame(
        [{"Metric": key, "Score": value, "Percentage": value * 100}
         for key, value in measured.items()]
    )
    metrics_df.to_csv(
        OUTPUT_DIR / "validation_metrics.csv", index=False
    )

    # Plot fresh evaluation metrics.
    plt.figure()
    bars = plt.bar(list(measured.keys()), list(measured.values()))
    plt.title("Trained YOLOv8 Model - Validation Performance")
    plt.ylabel("Score")
    plt.ylim(0, 1.05)

    for bar, value in zip(bars, measured.values()):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{value:.3f}",
            ha="center"
        )

    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "actual_validation_metrics.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()

    print("\nFresh evaluation plots saved in:")
    print(OUTPUT_DIR / "validation")
    print("\nMetric chart saved in:")
    print(OUTPUT_DIR / "actual_validation_metrics.png")
    print("Metric values saved in:")
    print(OUTPUT_DIR / "validation_metrics.csv")


if __name__ == "__main__":
    plot_training_history()
    evaluate_saved_model()

    print("\nAll available plots have been generated.")