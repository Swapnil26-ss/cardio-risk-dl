from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_model(model_name, y_true, y_prob, threshold=0.5):
    """Calculate clinical classification metrics from predicted probabilities."""
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "Model": model_name,
        "Accuracy": round(accuracy_score(y_true, y_pred), 4),
        "Precision": round(precision_score(y_true, y_pred), 4),
        "Recall": round(recall_score(y_true, y_pred), 4),
        "F1_Score": round(f1_score(y_true, y_pred), 4),
        "ROC_AUC": round(roc_auc_score(y_true, y_prob), 4),
        "PR_AUC": round(average_precision_score(y_true, y_prob), 4),
    }