import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from src.config import ARTIFACTS_DIR, PROCESSED_DIR
from src.dl_models import TabularMLP
from src.metrics import evaluate_model


def set_seed(seed=42):
    """Fix random seeds for reproducible Deep Learning training."""
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    set_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"1. Using device: {device}")

    # Load processed splits (Test set remains locked!)
    data = np.load(PROCESSED_DIR / "cardio_splits.npz")
    X_train = torch.tensor(data["X_train"], dtype=torch.float32)
    y_train = torch.tensor(data["y_train"], dtype=torch.float32)
    X_val = torch.tensor(data["X_val"], dtype=torch.float32)
    y_val_np = data["y_val"]

    train_loader = DataLoader(
        TensorDataset(X_train, y_train), batch_size=256, shuffle=True
    )

    model = TabularMLP(input_dim=X_train.shape[1]).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    best_auc = 0.0
    patience = 8
    patience_counter = 0
    history = {"epoch": [], "train_loss": [], "val_auc": []}

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    best_model_path = ARTIFACTS_DIR / "mlp_best.pt"

    print("2. Starting Deep MLP training...")
    for epoch in range(1, 51):
        model.train()
        train_loss = 0.0

        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(batch_x)

        train_loss /= len(X_train)

        # Validation evaluation
        model.eval()
        with torch.no_grad():
            val_logits = model(X_val.to(device))
            val_probs = torch.sigmoid(val_logits).cpu().numpy()
        val_auc = roc_auc_score(y_val_np, val_probs)
        scheduler.step(val_auc)

        history["epoch"].append(epoch)
        history["train_loss"].append(round(train_loss, 5))
        history["val_auc"].append(round(val_auc, 5))

        print(f"Epoch {epoch:02d} | Train Loss: {train_loss:.4f} | Val ROC_AUC: {val_auc:.4f}")

        if val_auc > best_auc:
            best_auc = val_auc
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping triggered at epoch {epoch}.")
                break

    # Save training history
    with open(ARTIFACTS_DIR / "mlp_history.json", "w") as f:
        json.dump(history, f, indent=2)

    # Load best saved weights and evaluate on Validation
    model.load_state_dict(
        torch.load(best_model_path, map_location=device, weights_only=True)
    )
    model.eval()
    with torch.no_grad():
        best_val_probs = torch.sigmoid(model(X_val.to(device))).cpu().numpy()

    mlp_result = evaluate_model("Deep MLP (PyTorch)", y_val_np, best_val_probs)

    benchmark_path = ARTIFACTS_DIR / "ml_benchmark_val.csv"
    if benchmark_path.exists():
        results_df = pd.read_csv(benchmark_path)
        results_df = results_df[results_df["Model"] != "Deep MLP (PyTorch)"]
        results_df = pd.concat([results_df, pd.DataFrame([mlp_result])], ignore_index=True)
    else:
        results_df = pd.DataFrame([mlp_result])

    print("\n--- Validation Model Comparison (ML vs Deep MLP) ---")
    print(results_df.to_string(index=False))
    results_df.to_csv(ARTIFACTS_DIR / "all_models_val.csv", index=False)
    print(f"\n3. Saved best MLP weights to {best_model_path} and updated all_models_val.csv.")


if __name__ == "__main__":
    main()
    