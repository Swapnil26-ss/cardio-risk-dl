import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.config import ARTIFACTS_DIR, PROCESSED_DIR
from src.metrics import evaluate_model


def main():
    print("1. Loading processed train and validation splits...")
    data = np.load(PROCESSED_DIR / "cardio_splits.npz")
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]

    results = []

    # Model 1: Logistic Regression (Linear Baseline)
    print("2. Training Logistic Regression baseline...")
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    lr_probs = lr.predict_proba(X_val)[:, 1]
    results.append(evaluate_model("Logistic Regression", y_val, lr_probs))

    # Model 2: Random Forest (Non-linear Tree Baseline)
    print("3. Training Random Forest baseline...")
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=12, random_state=42, n_jobs=-1
    )
    rf.fit(X_train, y_train)
    rf_probs = rf.predict_proba(X_val)[:, 1]
    results.append(evaluate_model("Random Forest", y_val, rf_probs))

    # Print and save comparison table
    results_df = pd.DataFrame(results)
    print("\n--- Validation Baseline Results ---")
    print(results_df.to_string(index=False))

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(ARTIFACTS_DIR / "baseline_val_results.csv", index=False)
    joblib.dump(lr, ARTIFACTS_DIR / "lr_baseline.pkl")
    joblib.dump(rf, ARTIFACTS_DIR / "rf_baseline.pkl")
    print("\n4. Saved baseline results and models to artifacts/ successfully.")


if __name__ == "__main__":
    main()