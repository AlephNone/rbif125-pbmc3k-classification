"""
Phase 4 (Optional/Diagnostic): Held-Out Test Set UMAP and Canonical Marker Dot Plots.

Biological & Analytical Context:
- Visualizes the held-out test cohort (matching the 80/20 stratified split in Phase 3)
  across four side-by-side panels: ground-truth `cell_type` plus predictions from
  Logistic Regression, Random Forest, and PyTorch MLP.
- UMAP provides a 2D neighborhood view of cell-type geometry and potential boundary
  ambiguities, while canonical PBMC marker dot plots connect predicted groups back
  to known immune lineage expression (fraction expressing + mean expression).
"""

#Block 1: Imports, Constants, UMAP Helpers, and Dot Plot Helper

from pathlib import Path
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# Match Phase 2/3 split and seed conventions for exact test-set alignment
SEED = 42
TEST_SIZE = 0.20
N_PCS = 30
N_NEIGHBORS = 15
MLP_EPOCHS = 25
MLP_BATCH_SIZE = 64
MLP_LR = 1e-3
MLP_WEIGHT_DECAY = 1e-4

# Canonical PBMC marker panel across major lymphoid, myeloid, and megakaryocyte lineages
MARKER_GENES = [
    "CD79A", "MS4A1",          # B cells
    "CD3D", "CD3E", "CD8A",   # T cells (general + CD8 cytotoxic)
    "NKG7", "GNLY",           # NK cells
    "LYZ", "CD14", "FCGR3A",  # Monocytes (CD14+ classical & FCGR3A+/CD16+ non-classical)
    "PPBP",                   # Platelets / megakaryocytes
]


class CellTypeMLP(nn.Module):
    """Feedforward classifier matching the Phase 3 MLP architecture."""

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


def fit_predict_models(
    X_train: np.ndarray, y_train: np.ndarray, X_test: np.ndarray, num_classes: int
) -> dict[str, np.ndarray]:
    """Train Logistic Regression, Random Forest, and PyTorch MLP on scaled training data."""
    lr = LogisticRegression(max_iter=1000, random_state=SEED)
    lr.fit(X_train, y_train)
    lr_pred = lr.predict(X_test)

    rf = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED)
    rf.fit(X_train, y_train)
    rf_pred = rf.predict(X_test)

    torch.manual_seed(SEED)
    device = torch.device("cpu")
    ds = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long),
    )
    loader = DataLoader(ds, batch_size=MLP_BATCH_SIZE, shuffle=True)

    mlp = CellTypeMLP(X_train.shape[1], num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(mlp.parameters(), lr=MLP_LR, weight_decay=MLP_WEIGHT_DECAY)

    mlp.train()
    for _ in range(MLP_EPOCHS):
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(mlp(bx), by)
            loss.backward()
            optimizer.step()

    mlp.eval()
    with torch.no_grad():
        logits = mlp(torch.tensor(X_test, dtype=torch.float32, device=device))
        mlp_pred = torch.argmax(logits, dim=1).cpu().numpy()

    return {
        "LogisticRegression": lr_pred,
        "RandomForest": rf_pred,
        "PyTorch_MLP": mlp_pred,
    }


# Block 2: UMAP & Dot Plot Generation and Main Entry Point
def compute_test_umap(adata_hvg: sc.AnnData, test_idx: np.ndarray) -> np.ndarray:
    """Compute 2D UMAP coordinates for the held-out test cells using HVG log-normalized values."""
    adata_work = adata_hvg.copy()
    # Dense array for PCA/UMAP stability on CPU
    if hasattr(adata_work.X, "toarray"):
        adata_work.X = adata_work.X.toarray()
    sc.pp.scale(adata_work, max_value=10)
    n_comps = min(N_PCS, adata_work.n_vars - 1, adata_work.n_obs - 1)
    sc.tl.pca(adata_work, n_comps=n_comps, svd_solver="arpack", random_state=SEED)
    sc.pp.neighbors(adata_work, n_neighbors=N_NEIGHBORS, n_pcs=n_comps, random_state=SEED)
    sc.tl.umap(adata_work, random_state=SEED)
    return adata_work.obsm["X_umap"][test_idx]


def plot_four_panel_umap(
    coords: np.ndarray,
    panel_labels: dict[str, np.ndarray],
    all_categories: list[str],
    out_path: Path,
) -> None:
    """Save a 2x2 UMAP comparison across True labels and the three classifier predictions."""
    cmap = plt.get_cmap("tab10")
    color_map = {cat: cmap(i % 10) for i, cat in enumerate(all_categories)}

    fig, axes = plt.subplots(2, 2, figsize=(13, 10), dpi=200)
    axes_flat = axes.ravel()

    x_min, x_max = coords[:, 0].min() - 0.5, coords[:, 0].max() + 0.5
    y_min, y_max = coords[:, 1].min() - 0.5, coords[:, 1].max() + 0.5

    for ax, (title, labels) in zip(axes_flat, panel_labels.items()):
        for cat in all_categories:
            mask = labels == cat
            if np.any(mask):
                ax.scatter(
                    coords[mask, 0],
                    coords[mask, 1],
                    s=14,
                    alpha=0.85,
                    color=color_map[cat],
                    label=cat,
                    edgecolors="none",
                )
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_title(title)
        ax.set_xlabel("UMAP_1")
        ax.set_ylabel("UMAP_2")

    # Shared legend outside right column so panels stay clean
    handles, labels_leg = axes_flat[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels_leg,
        title="Cell Type",
        loc="center right",
        bbox_to_anchor=(1.14, 0.5),
        frameon=True,
    )
    fig.suptitle("Held-Out Test Set UMAP: Ground Truth vs. Model Predictions", y=0.98)
    fig.tight_layout(rect=[0, 0, 0.96, 0.95])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_four_panel_dotplot(
    adata_test_base: sc.AnnData,
    panel_labels: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Save a 2x2 canonical marker dot plot across True and predicted test-set groupings."""
    available_markers = [g for g in MARKER_GENES if g in adata_test_base.var_names]
    if not available_markers:
        raise ValueError("None of the configured MARKER_GENES were found in adata.var_names.")

    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=200)
    axes_flat = axes.ravel()

    for ax, (title, labels) in zip(axes_flat, panel_labels.items()):
        sub = adata_test_base.copy()
        sub.obs["group"] = pd.Categorical(labels)
        # Scanpy dotplot returns a dict with 'mainplot_ax' when given an existing ax
        dp = sc.pl.dotplot(
            sub,
            var_names=available_markers,
            groupby="group",
            ax=ax,
            show=False,
            return_fig=True,
            standard_scale="var",
        )
        # Render into target subplot cleanly if scanpy creates its own axes
        ax.set_title(title)
        if dp is not None:
            plt.close(dp.fig)

    # Re-generate cleanly into dedicated subplots via matrix/scatter calculation for rock-solid layout
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(16, 11), dpi=200)
    axes_flat = axes.ravel()

    expr_mat = (
        adata_test_base[:, available_markers].X.toarray()
        if hasattr(adata_test_base[:, available_markers].X, "toarray")
        else np.asarray(adata_test_base[:, available_markers].X)
    )
    # Column-wise min-max/z-score scaling across test cells for comparable color scale
    col_mean = expr_mat.mean(axis=0, keepdims=True)
    col_std = expr_mat.std(axis=0, keepdims=True)
    col_std = np.where(col_std == 0, 1.0, col_std)
    scaled_mat = (expr_mat - col_mean) / col_std

    for ax, (title, labels) in zip(axes_flat, panel_labels.items()):
        groups = sorted(pd.unique(labels))
        n_g, n_m = len(groups), len(available_markers)

        frac_arr = np.zeros((n_g, n_m), dtype=float)
        mean_arr = np.zeros((n_g, n_m), dtype=float)

        for i, g in enumerate(groups):
            mask = labels == g
            frac_arr[i] = np.mean(expr_mat[mask] > 0, axis=0)
            mean_arr[i] = np.mean(scaled_mat[mask], axis=0)

        yy, xx = np.meshgrid(np.arange(n_g), np.arange(n_m), indexing="ij")
        sc_plot = ax.scatter(
            xx.ravel(),
            yy.ravel(),
            s=np.clip(frac_arr.ravel() * 260.0, 8.0, 260.0),
            c=mean_arr.ravel(),
            cmap="viridis",
            vmin=-1.5,
            vmax=2.5,
            edgecolors="black",
            linewidths=0.4,
        )
        ax.set_xticks(np.arange(n_m))
        ax.set_xticklabels(available_markers, rotation=45, ha="right")
        ax.set_yticks(np.arange(n_g))
        ax.set_yticklabels(groups)
        ax.set_title(title)
        ax.grid(True, linestyle=":", alpha=0.4)
        cbar = fig.colorbar(sc_plot, ax=ax, fraction=0.03, pad=0.02)
        cbar.set_label("Z-scaled expr", fontsize=8)

    fig.suptitle(
        "Held-Out Test Set Marker Dot Plot (Size = % Expressing, Color = Mean Z-Expression)",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    """Run held-out test UMAP and canonical marker dot plot comparisons."""
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    project_dir = Path(__file__).resolve().parent.parent
    data_dir = project_dir / "data"
    results_dir = project_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    h5ad_path = data_dir / "pbmc3k_clean.h5ad"
    if not h5ad_path.exists():
        raise FileNotFoundError(f"Missing {h5ad_path}. Run src/01_qc_preprocess.py first.")

    adata = sc.read_h5ad(h5ad_path)
    # Use log-normalized raw snapshot if available so marker gene names are all present
    adata_full = adata.raw.to_adata() if adata.raw is not None else adata.copy()

    if "highly_variable" in adata.var.columns and adata.var["highly_variable"].sum() > 0:
        adata_hvg = adata[:, adata.var["highly_variable"]].copy()
    else:
        adata_hvg = adata.copy()

    X = adata_hvg.X.toarray() if hasattr(adata_hvg.X, "toarray") else np.asarray(adata_hvg.X)
    X = np.asarray(X, dtype=np.float32)

    labels_str = adata.obs["cell_type"].astype(str).values
    encoder = LabelEncoder()
    y = encoder.fit_transform(labels_str)
    all_categories = sorted(list(encoder.classes_))

    indices = np.arange(adata.n_obs)
    train_idx, test_idx = train_test_split(
        indices,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=y,
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X[train_idx])
    X_test = scaler.transform(X[test_idx])

    pred_encoded = fit_predict_models(X_train, y[train_idx], X_test, num_classes=len(all_categories))

    panel_labels = {
        "True Cell Type": labels_str[test_idx],
        "Logistic Regression": encoder.inverse_transform(pred_encoded["LogisticRegression"]),
        "Random Forest": encoder.inverse_transform(pred_encoded["RandomForest"]),
        "PyTorch MLP": encoder.inverse_transform(pred_encoded["PyTorch_MLP"]),
    }

    umap_coords = compute_test_umap(adata_hvg, test_idx)
    umap_path = results_dir / "fig3_test_umap_4panel.png"
    plot_four_panel_umap(umap_coords, panel_labels, all_categories, umap_path)

    adata_test = adata_full[test_idx].copy()
    dotplot_path = results_dir / "fig4_test_dotplot_4panel.png"
    plot_four_panel_dotplot(adata_test, panel_labels, dotplot_path)

    print(f"Saved 4-panel UMAP:     {umap_path}")
    print(f"Saved 4-panel dot plot: {dotplot_path}")


if __name__ == "__main__":
    main()
