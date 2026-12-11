import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.config import ARTIFACTS_DIR, PROCESSED_DIR
from src.metrics import evaluate_model


def main():
    print("1. Loading processed train and validation splits...")
    data = np.load(PROCESSED_DIR / "cardio_splits.npz")
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]

    print("2. Training XGBoost with early stopping...")
    xgb = XGBClassifier(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="auc",
        early_stopping_rounds=30,
        random_state=42,
        n_jobs=-1,
    )

    xgb.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=50,
    )

    print(f"\nBest iteration: {xgb.best_iteration}")

    # Evaluate on validation set only (Test set remains locked!)
    xgb_probs = xgb.predict_proba(X_val)[:, 1]
    xgb_result = evaluate_model("XGBoost", y_val, xgb_probs)

    # Combine with Day 6 baseline results
    baseline_path = ARTIFACTS_DIR / "baseline_val_results.csv"
    if baseline_path.exists():
        results_df = pd.read_csv(baseline_path)
        results_df = results_df[results_df["Model"] != "XGBoost"]
        results_df = pd.concat(
            [results_df, pd.DataFrame([xgb_result])], ignore_index=True
        )
    else:
        results_df = pd.DataFrame([xgb_result])

    print("\n--- ML Benchmark Comparison (Validation) ---")
    print(results_df.to_string(index=False))

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(ARTIFACTS_DIR / "ml_benchmark_val.csv", index=False)
    joblib.dump(xgb, ARTIFACTS_DIR / "xgb_benchmark.pkl")
    print("\n3. Saved XGBoost model and ml_benchmark_val.csv to artifacts/.")


if __name__ == "__main__":
    main()