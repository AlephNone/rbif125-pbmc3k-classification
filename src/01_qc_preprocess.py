
# Block 1: Header, Parameters, Data Loading, QC, and Normalization
"""
Phase 2: Quality Control (QC) and Preprocessing for PBMC 3k scRNA-seq Classification.

Biological & Analytical Context:
- Raw count matrices (pbmc3k) contain empty droplets, lysed/dying cells, and low-count
  technical noise. Filtering on minimum genes per cell, minimum expressing cells per gene,
  and mitochondrial read fraction (% MT-) helps retain viable single cells.
- Reference cell-type annotations from pbmc3k_processed are aligned by barcode so
  supervised models in Phase 3 have curated ground-truth labels.
- Counts are preserved in `adata.layers["counts"]` before library-size normalization
  (10,000 counts/cell) and log1p transformation, with top 2,000 highly variable genes
  (HVGs) flagged for downstream feature selection.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
import seaborn as sns

# Reproducibility and transparent QC/preprocessing thresholds
SEED = 42
MIN_GENES = 200       # Minimum detected genes per cell to filter low-complexity/empty droplets
MIN_CELLS = 3         # Minimum cells expressing a gene to remove ultra-rare/noisy transcripts
MAX_PCT_MT = 5.0      # Upper % mitochondrial counts threshold to exclude stressed/dying cells
TARGET_SUM = 1e4      # Library-size normalization factor (CPM-like 10k scaling)
N_TOP_GENES = 2000    # Number of highly variable genes (HVGs) to identify via Seurat flavor


def main() -> None:
    """Run QC filtering, normalization, HVG selection, and save artifacts."""
    np.random.seed(SEED)
    sc.settings.verbosity = 1

    # Resolve project directories relative to this script (src/ -> project root)
    project_dir = Path(__file__).resolve().parent.parent
    data_dir = project_dir / "data"
    results_dir = project_dir / "results"
    data_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Load raw PBMC 3k counts and processed reference object containing cell-type labels
    adata_raw = sc.datasets.pbmc3k()
    adata_raw.var_names_make_unique()

    adata_ref = sc.datasets.pbmc3k_processed()
    adata_ref.obs_names_make_unique()

    # Detect available label column in reference dataset
    label_col = None
    for candidate in ["louvain", "cell_type", "clusters"]:
        if candidate in adata_ref.obs.columns:
            label_col = candidate
            break
    if label_col is None:
        raise KeyError(
            f"Could not find cell-type label column in pbmc3k_processed.obs: {list(adata_ref.obs.columns)}"
        )

    # Align raw counts and reference labels strictly on shared cell barcodes
    common_barcodes = adata_raw.obs_names.intersection(adata_ref.obs_names)
    if len(common_barcodes) == 0:
        raise ValueError("No overlapping cell barcodes between pbmc3k and pbmc3k_processed.")

    adata = adata_raw[common_barcodes].copy()
    adata.obs["cell_type"] = adata_ref.obs.loc[common_barcodes, label_col].astype(str)
    adata = adata[adata.obs["cell_type"].notna() & (adata.obs["cell_type"] != "nan")].copy()

    # Flag mitochondrial genes (human convention: MT- prefix) and compute pre-filter QC stats
    adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(
        adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True
    )

    pre_cells, pre_genes = adata.n_obs, adata.n_vars
    pre_df = adata.obs[["n_genes_by_counts", "total_counts", "pct_counts_mt"]].copy()
    pre_df["stage"] = "Pre-QC"

    # Apply cell and gene filters sequentially, then remove high-mitochondrial cells
    sc.pp.filter_cells(adata, min_genes=MIN_GENES)
    sc.pp.filter_genes(adata, min_cells=MIN_CELLS)
    adata = adata[adata.obs["pct_counts_mt"] < MAX_PCT_MT].copy()

    # Recompute post-filter QC metrics so summary statistics reflect the cleaned cohort
    adata.var["mt"] = adata.var_names.str.upper().str.startswith("MT-")
    sc.pp.calculate_qc_metrics(
        adata, qc_vars=["mt"], percent_top=None, log1p=False, inplace=True
    )
    post_cells, post_genes = adata.n_obs, adata.n_vars
    post_df = adata.obs[["n_genes_by_counts", "total_counts", "pct_counts_mt"]].copy()
    post_df["stage"] = "Post-QC"

    # Preserve raw filtered counts before library-size normalization and log1p transform
    adata.layers["counts"] = adata.X.copy()
    sc.pp.normalize_total(adata, target_sum=TARGET_SUM)
    sc.pp.log1p(adata)
    adata.raw = adata.copy()

    # Annotate HVGs without subsetting so all filtered genes remain available if needed
    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=min(N_TOP_GENES, adata.n_vars),
        flavor="seurat",
        subset=False,
    )


# Block 2: Summary Table, Violin QC Figure, AnnData Export, and Runner
# Build tabular QC summary comparing Pre-QC and Post-QC distributions and thresholds
    qc_summary = pd.DataFrame(
        [
            {
                "stage": "Pre-QC",
                "n_cells": pre_cells,
                "n_genes": pre_genes,
                "median_genes_per_cell": float(pre_df["n_genes_by_counts"].median()),
                "median_total_counts": float(pre_df["total_counts"].median()),
                "median_pct_mt": float(pre_df["pct_counts_mt"].median()),
                "min_genes_filter": MIN_GENES,
                "min_cells_filter": MIN_CELLS,
                "max_pct_mt_filter": MAX_PCT_MT,
                "n_hvg": int(adata.var["highly_variable"].sum()),
            },
            {
                "stage": "Post-QC",
                "n_cells": post_cells,
                "n_genes": post_genes,
                "median_genes_per_cell": float(post_df["n_genes_by_counts"].median()),
                "median_total_counts": float(post_df["total_counts"].median()),
                "median_pct_mt": float(post_df["pct_counts_mt"].median()),
                "min_genes_filter": MIN_GENES,
                "min_cells_filter": MIN_CELLS,
                "max_pct_mt_filter": MAX_PCT_MT,
                "n_hvg": int(adata.var["highly_variable"].sum()),
            },
        ]
    )
    qc_summary_path = results_dir / "qc_summary.csv"
    qc_summary.to_csv(qc_summary_path, index=False)

    # Generate side-by-side Pre-QC vs. Post-QC violin plots for key diagnostic metrics
    combined_qc = pd.concat([pre_df, post_df], ignore_index=True)
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), dpi=200)

    metrics = [
        ("n_genes_by_counts", "Genes Detected per Cell", False),
        ("total_counts", "Total UMI Counts per Cell", True),
        ("pct_counts_mt", "Mitochondrial Reads (%)", False),
    ]
    for ax, (col, title, use_log) in zip(axes, metrics):
        sns.violinplot(
            data=combined_qc,
            x="stage",
            y=col,
            hue="stage",
            ax=ax,
            inner="box",
            cut=0,
            legend=False,
        )
        if use_log:
            ax.set_yscale("log")
        ax.set_title(title)
        ax.set_xlabel("")

    # Overlay QC cutoff lines on relevant panels for visual verification
    axes[0].axhline(
        MIN_GENES, color="crimson", linestyle="--", linewidth=1, label=f"min_genes={MIN_GENES}"
    )
    axes[0].legend(loc="upper right", fontsize=8)
    axes[2].axhline(
        MAX_PCT_MT, color="crimson", linestyle="--", linewidth=1, label=f"max_mt={MAX_PCT_MT}%"
    )
    axes[2].legend(loc="upper right", fontsize=8)

    fig.suptitle(
        f"PBMC 3k QC Metrics (Cells: {pre_cells} -> {post_cells}, Genes: {pre_genes} -> {post_genes})"
    )
    fig.tight_layout()
    fig_path = results_dir / "fig1_qc_metrics.png"
    fig.savefig(fig_path, dpi=200)
    plt.close(fig)

    # Persist preprocessed AnnData object for Phase 3 model training and evaluation
    out_h5ad = data_dir / "pbmc3k_clean.h5ad"
    adata.write_h5ad(out_h5ad)

    print(f"Saved QC summary: {qc_summary_path}")
    print(f"Saved QC figure:  {fig_path}")
    print(f"Saved AnnData:    {out_h5ad}")
    print(qc_summary.to_string(index=False))


if __name__ == "__main__":
    main()

    