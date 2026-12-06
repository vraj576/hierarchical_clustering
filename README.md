# Hierarchical Clustering: Finding Customer Groups Without Choosing How Many

**Course:** STOR 565: Machine Learning (Fall 2026) — University of North Carolina at Chapel Hill  
**Authors:** Jason Charwin, Jiya Gupta, Vraj Hingoo, Rahul Kumaresan, Joshua Senthil

---

## 1. Overview & Reproducibility Package

This archive contains the primary Jupyter Notebook (`analysis.ipynb`), standalone Python script (`analysis.py`), and dependency specification (`requirements.txt`) for our STOR 565 Final Project Report. Running either `analysis.ipynb` or `analysis.py` regenerates every numerical result, CSV record (`heldout_results.csv`), and figure reported in the paper (`analysis.py` also writes a JSON summary, `results.json`):

- **Dataset Integrity Verification (Section 4.1 & Appendix):** Verifies `440` rows, zero missing entries, `Channel` counts (`298` Horeca, `142` Retail), `Region` counts (`316` Other, `77` Lisbon, `47` Oporto), and the minimum, maximum, mean, and standard deviation of all six spending columns against the UCI repository metadata.
- **Mathematical Derivation Verification (Section 3 & Appendix):** Numerically verifies the closed-form Ward merge-cost identity (Section 3), SciPy's $\sqrt{2\Delta}$ height scaling (`9.553`), and the 5-point worked example merge heights (`[1, 1, 2, 4]` for Single linkage and `[1, 1, 3, 8]` for Complete linkage).
- **Full-Dataset Clustering & Profiles (Sections 4 & 6):**
  - Generates **Table 2** (2-cluster cuts across all four linkage rules on log-standardized data plus the unlogged Ward control), largest-gap tree selection (`K_hat = 2` between heights `24.5` and `35.2`), silhouette scores (`K=2: 0.258`, `K=3: 0.255`, `K=10: 0.122`), cluster median spending ratios, and the `382 / 440` (`86.8%`) blind channel recovery matrix.
  - Saves report **Figure 3** (`fig2_dendrograms.png`), report **Figure 2** (`fig4_clusters.png`), and a supplementary log-transform figure (`fig3_log_transform.png`).
- **Out-of-Sample Comparison vs. $k$NN (Sections 4.2, 5, & 6):**
  - Runs `20` stratified `80/20` train/test splits (`seed = 0`) with `5`-fold inner cross-validation over $k \in \{1, 3, 5, 7, 9, 11, 15, 21\}$ and $K \in \{2, \dots, 20\}$ (refitting `StandardScaler` strictly inside every fold to prevent data leakage).
  - Exports per-split results to `heldout_results.csv`, saves report **Figure 1** (`fig1_heldout_accuracy.png`), and prints **Table 1** (`kNN` CV, `Ward tree` CV $K$, `Ward tree` $K=2$, and `Always predict Horeca`).

---

## 2. Dataset Source & Access

- **Dataset:** UCI Wholesale Customers Dataset (Cardoso, 2013)
- **UCI Repository Page:** https://archive.ics.uci.edu/ml/datasets/wholesale+customers
- **DOI:** https://doi.org/10.24432/C5030X
- **Direct CSV Endpoint:** https://archive.ics.uci.edu/ml/machine-learning-databases/00292/Wholesale%20customers%20data.csv

Both `analysis.ipynb` and `analysis.py` use the included `Wholesale customers data.csv` and download it from the UCI endpoint above only if it is missing.

---

## 3. Environment Setup

Python **3.13** (or **3.10+**) is recommended. Install dependencies using `pip`:

```bash
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Dependencies (`requirements.txt`)
- `numpy>=1.26.0`
- `pandas>=2.1.0`
- `scipy>=1.11.0`
- `scikit-learn>=1.4.0`
- `matplotlib>=3.8.0`
- `jupyter>=1.0.0`

---

## 4. Execution Instructions

Run via Jupyter Notebook or directly from the terminal:

```bash
# Option A: Execute the Jupyter Notebook
jupyter notebook analysis.ipynb

# Option B: Run the standalone Python script
python3 analysis.py
```

Running either option writes:
1. `heldout_results.csv` (per-split held-out accuracies across all 20 stratified 80/20 splits)
2. `results.json` (complete structured record of all reported numbers and tables)
3. `fig1_heldout_accuracy.png` (Figure 1: 20-split test accuracy bar chart)
4. `fig2_dendrograms.png` (Figure 2: four-linkage dendrogram comparison)
5. `fig3_log_transform.png` (Figure 3: raw vs. log-transformed `Fresh` histograms and ARI comparison)
6. `fig4_clusters.png` (Figure 4: cluster median spending profile and confusion matrix heatmap)

## Included Data and Figure Numbering

- `Wholesale customers data.csv` is included, so no download is needed. It is the original UCI file, with the original column name `Delicassen`, which the integrity check expects. If the file is missing, the code downloads it from UCI.
- `analysis.ipynb` is saved with all outputs from a full run.
- Figures in the report: `fig1_heldout_accuracy.png` is Figure 1, `fig4_clusters.png` is Figure 2, and `fig2_dendrograms.png` is Figure 3. `fig3_log_transform.png` is a supplementary figure for the log-transform control (Table 2, last row).
- `additional_source.pdf` shows every notebook cell with its output (tables and figures), for reading without running anything.
