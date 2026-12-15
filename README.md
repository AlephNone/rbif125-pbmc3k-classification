# PBMC 3k scRNA-seq Cell-Type Classification Pipeline

A reproducible single-cell RNA-seq (scRNA-seq) preprocessing, supervised cell-type classification, and diagnostic visualization pipeline built for **RBIF-125: Bioinformatics Software Engineering and AI/ML** (Brandeis University). Using the benchmark PBMC 3k dataset (`scanpy`), the workflow compares a linear baseline (**Logistic Regression**), a tree ensemble (**Random Forest**), and a **PyTorch Multi-Layer Perceptron (MLP)** on 2,000 highly variable genes (HVGs), followed by held-out test-set UMAP and canonical lineage marker dot plots.

This project was developed with AI assistance using Gemini 3 Flash, Free tier.

## Repository Structure

```text
final_project/
├── data/
│   └── pbmc3k_clean.h5ad           # Filtered, log-normalized AnnData with HVGs & cell_type labels
├── results/
│   ├── qc_summary.csv               # Pre-QC vs. Post-QC summary statistics and thresholds
│   ├── fig1_qc_metrics.png          # Pre- vs. Post-QC violin plots (genes, UMIs, % MT)
│   ├── model_metrics.csv            # Held-out test accuracy, macro F1, and weighted F1 per model
│   ├── predictions_test.csv         # Test-set cell barcodes, true labels, predictions & max probs
│   ├── fig2_model_comparison.png    # Model metric comparison & confusion matrix
│   ├── fig3_test_umap_4panel.png    # 4-panel test UMAP (True vs. 3 model predictions)
│   └── fig4_test_dotplot_4panel.png # 4-panel canonical marker gene dot plot
├── src/
│   ├── 01_qc_preprocess.py          # Phase 2: QC filtering, normalization, HVG selection & export
│   ├── 02_train_evaluate.py         # Phase 3: Stratified split, baselines, PyTorch MLP & metrics
│   └── 03_umap_dotplot.py           # Phase 4: Held-out test UMAP and lineage marker dot plots
├── environment.yml                  # Conda/pip environment specification (rbif125)
└── README.md
```

## Environment Setup (WSL2 + Conda)

This project was developed in **WSL2 (Ubuntu)** and **VS Code** using the `rbif125` Conda environment (`Python 3.12`, CPU-only PyTorch).

1. **Create or activate the Conda environment** from `environment.yml`:
   ```bash
   conda env create -f environment.yml
   conda activate rbif125
   ```

2. **WSL2 `libstdc++` / `CXXABI_1.3.15` note:** In some WSL2 setups, `llvmlite` / `scanpy` may fail to find `CXXABI_1.3.15` if an older system or Conda library path conflicts at load time. Setting `LD_PRELOAD` inside a Conda activation hook avoids polluting global `LD_LIBRARY_PATH`:
   ```bash
   mkdir -p "$CONDA_PREFIX/etc/conda/activate.d"
   printf 'export LD_PRELOAD="$CONDA_PREFIX/lib/libstdc++.so.6"\n' > "$CONDA_PREFIX/etc/conda/activate.d/libstdcxx.sh"
   conda deactivate && conda activate rbif125
   ```

## Pipeline Execution Order

Run all scripts from the repository root (`module8/final_project`) with `rbif125` active:

```bash
python src/01_qc_preprocess.py
python src/02_train_evaluate.py
python src/03_umap_dotplot.py
```

### Stage Overview

1. **`src/01_qc_preprocess.py` (QC & Preprocessing):**
   - Loads raw counts (`sc.datasets.pbmc3k()`) and aligns barcodes with reference annotations (`sc.datasets.pbmc3k_processed()`).
   - Computes pre- and post-filter QC metrics (`n_genes_by_counts`, `total_counts`, `pct_counts_mt` for `MT-` genes) using `min_genes=200`, `min_cells=3`, and `pct_counts_mt < 5.0` (`2,638` cells and `13,656` genes post-QC).
   - Stores raw counts in `adata.layers["counts"]`, normalizes to `1e4` counts/cell (`log1p`), flags the top `2,000` Seurat HVGs, and saves `data/pbmc3k_clean.h5ad`, `results/qc_summary.csv`, and `results/fig1_qc_metrics.png`.

2. **`src/02_train_evaluate.py` (Model Training & Evaluation):**
   - Performs a stratified `80/20` train/test split (`2,110` train / `528` test cells, `seed=42`) on the `2,000` HVGs and fits `StandardScaler` strictly on the training split to avoid data leakage.
   - Evaluates **Logistic Regression**, **Random Forest**, and a CPU **PyTorch MLP** (`BatchNorm1d`, `ReLU`, `Dropout`, `AdamW`), saving `results/model_metrics.csv`, `results/predictions_test.csv`, and `results/fig2_model_comparison.png`.

3. **`src/03_umap_dotplot.py` (UMAP & Canonical Marker Dot Plots):**
   - Generates a 4-panel held-out test UMAP (`fig3_test_umap_4panel.png`) and a 4-panel marker expression dot plot (`fig4_test_dotplot_4panel.png`) across **True Cell Type**, **Logistic Regression**, **Random Forest**, and **PyTorch MLP** using canonical PBMC markers (`CD79A`, `MS4A1`, `CD3D`, `CD3E`, `CD8A`, `NKG7`, `GNLY`, `LYZ`, `CD14`, `FCGR3A`, `PPBP`).

## Key Results Summary

On the held-out test set (`528` cells, `2,000` HVG features):

| Model | Accuracy | Macro F1 | Weighted F1 |
| :--- | :---: | :---: | :---: |
| **PyTorch_MLP** | **0.9451** | **0.9179** | **0.9449** |
| **LogisticRegression** | 0.9375 | 0.9097 | 0.9364 |
| **RandomForest** | 0.9261 | 0.8752 | 0.9240 |

- **PyTorch_MLP** achieves the strongest overall and macro-averaged performance, while **LogisticRegression** closely follows due to strong linear separability of log-normalized marker signatures across major PBMC lineages.
- Lower **Macro F1** relative to **Weighted F1** across models reflects greater difficulty on smaller/rarer cell subpopulations compared with abundant immune lineages.
- Four-panel UMAP and marker dot plots confirm coherent cluster geometry and expected lineage marker expression across true and predicted test labels.

## GitHub Notes & Limitations

- **Large artifacts:** `.h5ad` files (`data/pbmc3k_clean.h5ad` and any cached AnnData files) can be large for GitHub; consider adding `data/*.h5ad` (or `data/`) to `.gitignore` if keeping the repository lightweight, while keeping `src/`, `environment.yml`, `README.md`, and `results/` summary tables/figures tracked.
- **Dataset & scope:** Evaluated on a single benchmark cohort (`pbmc3k`) with a single stratified train/test split (`seed=42`) on CPU; multi-donor batch integration and cross-dataset generalization are outside the current scope.