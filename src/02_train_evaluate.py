"""
Phase 3: Supervised Cell-Type Classification & Evaluation for PBMC 3k scRNA-seq.

Analytical & Modeling Rationale:
- Uses `data/pbmc3k_clean.h5ad` produced in Phase 2 and restricts features to the
  pre-selected Highly Variable Genes (HVGs) when available, reducing noise and keeping
  CPU training fast on a ThinkPad workstation.
- Applies a stratified 80/20 train/test split (`SEED=42`) so class proportions across
  PBMC populations are preserved in both evaluation and training sets.
- Fits feature standardization (`StandardScaler`) strictly on training features to
  prevent test-set leakage before training Logistic Regression, Random Forest, and a
  compact PyTorch Multi-Layer Perceptron (MLP).
"""

# Block 1: Imports, Configuration, Data Split, and Classical Models

from pathlib import Path
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# Reproducibility and training hyperparameters
SEED = 42
TEST_SIZE = 0.20
MLP_EPOCHS = 25
MLP_BATCH_SIZE = 64
MLP_LR = 1e-3
MLP_WEIGHT_DECAY = 1e-4


class CellTypeMLP(nn.Module):
    """Compact CPU-friendly feedforward network for scRNA-seq cell-type classification."""

    def __init__(self, in_features: int, num_classes: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Train PyTorch MLP on CPU and return predicted class probabilities on X_test."""
    torch.manual_seed(SEED)
    device = torch.device("cpu")

    train_ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    train_loader = DataLoader(train_ds, batch_size=MLP_BATCH_SIZE, shuffle=True)

    model = CellTypeMLP(in_features=X_train.shape[1], num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=MLP_LR, weight_decay=MLP_WEIGHT_DECAY
    )

    model.train()
    for _ in range(MLP_EPOCHS):
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        test_tensor = torch.tensor(X_test, dtype=torch.float32, device=device)
        probs = torch.softmax(model(test_tensor), dim=1).cpu().numpy()
    return probs

# Block 2: Evaluation, Visualization, Artifact Saving, and Entry Point
def main() -> None:
    """Load preprocessed AnnData, train classifiers, evaluate metrics, and save outputs."""
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    project_dir = Path(__file__).resolve().parent.parent
    data_dir = project_dir / "data"
    results_dir = project_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    h5ad_path = data_dir / "pbmc3k_clean.h5ad"
    if not h5ad_path.exists():
        raise FileNotFoundError(
            f"Missing {h5ad_path}. Run src/01_qc_preprocess.py first."
        )

    adata = sc.read_h5ad(h5ad_path)
    if "cell_type" not in adata.obs.columns:
        raise KeyError("Expected 'cell_type' column in adata.obs.")

    # Use HVGs when available to keep feature space focused and fast on CPU
    if "highly_variable" in adata.var.columns and adata.var["highly_variable"].sum() > 0:
        adata_sub = adata[:, adata.var["highly_variable"]].copy()
    else:
        adata_sub = adata.copy()

    # Convert sparse matrix to dense float32 array for tabular/MLP models
    X = adata_sub.X.toarray() if hasattr(adata_sub.X, "toarray") else np.asarray(adata_sub.X)
    X = np.asarray(X, dtype=np.float32)

    labels_raw = adata_sub.obs["cell_type"].astype(str).values
    barcodes = adata_sub.obs_names.values

    encoder = LabelEncoder()
    y = encoder.fit_transform(labels_raw)
    class_names = encoder.classes_

    # Stratified split preserves cell-type balance across train and test sets
    (
        X_train_raw,
        X_test_raw,
        y_train,
        y_test,
        barcodes_train,
        barcodes_test,
    ) = train_test_split(
        X,
        y,
        barcodes,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=y,
    )

    # Fit scaler strictly on training data to prevent leakage
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train_raw)
    X_test = scaler.transform(X_test_raw)

    # 1. Logistic Regression baseline
    lr_clf = LogisticRegression(max_iter=1000, random_state=SEED)
    lr_clf.fit(X_train, y_train)
    lr_probs = lr_clf.predict_proba(X_test)
    lr_preds = np.argmax(lr_probs, axis=1)

    # 2. Random Forest baseline
    rf_clf = RandomForestClassifier(
        n_estimators=300, n_jobs=-1, random_state=SEED
    )
    rf_clf.fit(X_train, y_train)
    rf_probs = rf_clf.predict_proba(X_test)
    rf_preds = np.argmax(rf_probs, axis=1)

    # 3. PyTorch MLP classifier
    mlp_probs = train_mlp(X_train, y_train, X_test, num_classes=len(class_names))
    mlp_preds = np.argmax(mlp_probs, axis=1)

    predictions_by_model = {
        "LogisticRegression": lr_preds,
        "RandomForest": rf_preds,
        "PyTorch_MLP": mlp_preds,
    }
    probs_by_model = {
        "LogisticRegression": lr_probs,
        "RandomForest": rf_probs,
        "PyTorch_MLP": mlp_probs,
    }

    # Compute summary metrics across all models
    metric_rows = []
    for model_name, y_pred in predictions_by_model.items():
        metric_rows.append(
            {
                "model": model_name,
                "n_features": int(X.shape[1]),
                "n_train": int(len(y_train)),
                "n_test": int(len(y_test)),
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "f1_macro": float(f1_score(y_test, y_pred, average="macro", zero_division=0)),
                "f1_weighted": float(
                    f1_score(y_test, y_pred, average="weighted", zero_division=0)
                ),
            }
        )

    metrics_df = pd.DataFrame(metric_rows).sort_values(by="f1_macro", ascending=False)
    metrics_path = results_dir / "model_metrics.csv"
    metrics_df.to_csv(metrics_path, index=False)

    # Save test-set predictions and top confidence scores
    pred_df = pd.DataFrame(
        {
            "barcode": barcodes_test,
            "true_cell_type": encoder.inverse_transform(y_test),
        }
    )
    for model_name, y_pred in predictions_by_model.items():
        pred_df[f"{model_name}_pred"] = encoder.inverse_transform(y_pred)
        pred_df[f"{model_name}_max_prob"] = np.max(probs_by_model[model_name], axis=1)

    preds_path = results_dir / "predictions_test.csv"
    pred_df.to_csv(preds_path, index=False)

    # Plot model comparison (left) and confusion matrix for best macro-F1 model (right)
    best_model = metrics_df.iloc[0]["model"]
    best_preds = predictions_by_model[best_model]
    cm = confusion_matrix(y_test, best_preds)

    melted_metrics = metrics_df.melt(
        id_vars="model",
        value_vars=["accuracy", "f1_macro", "f1_weighted"],
        var_name="metric",
        value_name="score",
    )

    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=200)

    sns.barplot(
        data=melted_metrics,
        x="model",
        y="score",
        hue="metric",
        ax=axes[0],
    )
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("Model Performance on Held-Out Test Set")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Score")
    axes[0].tick_params(axis="x", rotation=15)
    axes[0].legend(title="Metric", loc="lower right")

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axes[1],
    )
    axes[1].set_title(f"Confusion Matrix ({best_model})")
    axes[1].set_xlabel("Predicted Cell Type")
    axes[1].set_ylabel("True Cell Type")
    axes[1].tick_params(axis="x", rotation=35)
    axes[1].tick_params(axis="y", rotation=0)

    fig.tight_layout()
    fig_path = results_dir / "fig2_model_comparison.png"
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)

    print(f"Saved model metrics: {metrics_path}")
    print(f"Saved test preds:  {preds_path}")
    print(f"Saved figure:      {fig_path}")
    print(metrics_df.to_string(index=False))


if __name__ == "__main__":
    main()
