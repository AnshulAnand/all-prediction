"""Central defaults; CLI arguments can override the experiment settings."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_ROOT = Path(r"C:\Users\anand\Downloads\archive\Original")
CLASS_NAMES = ("Benign", "ALL")
FOLDER_LABELS = {"Benign": 0, "Early": 1, "Pre": 1, "Pro": 1}
IMAGE_SIZE = 224
BATCH_SIZE = 16
NUM_WORKERS = 0  # Stable in Windows scripts and notebooks.
LEARNING_RATE = 1e-3
FINE_TUNE_LEARNING_RATE = 1e-5
NUM_EPOCHS = 10
RANDOM_SEED = 42
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
NUM_CLASSES = 2
MODEL_PATH = PROJECT_ROOT / "models" / "best_efficientnet_b0.pth"
SPLIT_PATH = PROJECT_ROOT / "data" / "splits" / "image_splits.csv"
PLOTS_PATH = PROJECT_ROOT / "outputs" / "plots"
METRICS_PATH = PROJECT_ROOT / "outputs" / "metrics"
PREDICTIONS_PATH = PROJECT_ROOT / "outputs" / "predictions"
