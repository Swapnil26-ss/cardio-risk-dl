from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = BASE_DIR / "data" / "raw" / "cardio_train.csv"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
ARTIFACTS_DIR = BASE_DIR / "artifacts"

NUM_COLS = [
    "age_years", "height", "weight", "ap_hi", "ap_lo",
    "cholesterol", "gluc", "bmi", "pulse_pressure", "map"
]
BIN_COLS = ["gender", "smoke", "alco", "active"]