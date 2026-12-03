import json
import joblib
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

from src.config import PROCESSED_DIR, ARTIFACTS_DIR, NUM_COLS, BIN_COLS
from src.cleaning import load_raw_data, clean_medical_data
from src.features import engineer_features


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    print("1. Loading raw dataset...")
    raw_df = load_raw_data()
    print(f"   Raw shape: {raw_df.shape}")

    print("2. Cleaning medical anomalies...")
    clean_df = clean_medical_data(raw_df)
    print(f"   After cleaning shape: {clean_df.shape}")

    print("3. Engineering clinical features...")
    feat_df = engineer_features(clean_df)
    print(f"   Clean & engineered shape: {feat_df.shape}")

    feature_cols = NUM_COLS + BIN_COLS
    X = feat_df[feature_cols]
    y = feat_df["cardio"].values

    print("4. Performing stratified 70/15/15 split...")
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    print("5. Scaling numerical features (fit on train only)...")
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", RobustScaler(), NUM_COLS),
            ("bin", "passthrough", BIN_COLS),
        ]
    )
    X_train_scaled = preprocessor.fit_transform(X_train)
    X_val_scaled = preprocessor.transform(X_val)
    X_test_scaled = preprocessor.transform(X_test)

    print("6. Saving processed splits and artifacts...")
    np.savez_compressed(
        PROCESSED_DIR / "cardio_splits.npz",
        X_train=X_train_scaled, y_train=y_train,
        X_val=X_val_scaled, y_val=y_val,
        X_test=X_test_scaled, y_test=y_test,
    )
    joblib.dump(preprocessor, ARTIFACTS_DIR / "preprocessor.pkl")

    with open(ARTIFACTS_DIR / "feature_names.json", "w") as f:
        json.dump(feature_cols, f, indent=2)

    print("7. Done! Preprocessing pipeline completed successfully.")
    print(f"   Train: {X_train_scaled.shape} | Val: {X_val_scaled.shape} | Test: {X_test_scaled.shape}")
    print(f"   Positive class % -> Train: {y_train.mean()*100:.2f}% | Val: {y_val.mean()*100:.2f}% | Test: {y_test.mean()*100:.2f}%")


if __name__ == "__main__":
    main()