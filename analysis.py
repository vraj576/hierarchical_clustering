"""
STOR 565: Machine Learning (Fall 2026) — Final Project
Hierarchical Clustering: Finding Customer Groups Without Choosing How Many

Authors: Vraj Hingoo, Jiya Gupta, Rahul Kumaresan, Joshua Senthil, Jason Charwin

Standalone Python mirror of `analysis.ipynb` (`analysis.py`):
  - Loads UCI Wholesale Customers dataset (n = 440, 6 annual spending features) and
    verifies row count, Channel/Region counts, and column summary statistics
  - Verifies the worked 5-point example & closed-form Ward SSE identity (Section 3 & Appendix)
  - Computes skewness before and after ln(x + 1) + standardization (Section 4.1)
  - Generates Table 2 (2-cluster cuts across all 4 linkages + unlogged Ward control),
    largest-gap rule, silhouette sweep, median spending profiles, confusion matrix,
    and Figures 2, 3, and 4 (Sections 4 & 6)
  - Runs 20 stratified 80/20 splits (seed 0) with 5-fold inner CV and leak-free fold
    standardization comparing kNN vs. Ward (CV K and K=2), exports `heldout_results.csv`,
    and generates Table 1 & Figure 1 (Sections 4.2, 5, & 6)
  - Evaluates small-label subsamples (6 to 40 labeled customers) (Section 6)
  - Saves structured summary metrics to `results.json`
"""

import json
import os
import time
import urllib.request
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram, set_link_color_palette
from scipy.stats import skew
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    adjusted_rand_score,
    silhouette_score,
    confusion_matrix,
    accuracy_score,
)
from sklearn.model_selection import StratifiedShuffleSplit, StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

UCI_CSV_URL = (
    "https://archive.ics.uci.edu/ml/machine-learning-databases/"
    "00292/Wholesale%20customers%20data.csv"
)
LOCAL_CSV_PATH = "Wholesale customers data.csv"

FEATURE_COLS = [
    "Fresh",
    "Milk",
    "Grocery",
    "Frozen",
    "Detergents_Paper",
    "Delicassen",
]
DISPLAY_COLS = ["Fresh", "Milk", "Grocery", "Frozen", "Det./Paper", "Deli"]

# Reference UCI Wholesale Customers summary statistics (Cardoso, 2013)
UCI_REFERENCE_STATS = {
    "Fresh": {"min": 3, "max": 112151, "mean": 12000.30, "std": 12647.33},
    "Milk": {"min": 55, "max": 73498, "mean": 5796.27, "std": 7380.38},
    "Grocery": {"min": 3, "max": 92780, "mean": 7951.28, "std": 9503.16},
    "Frozen": {"min": 25, "max": 60869, "mean": 3071.93, "std": 4854.67},
    "Detergents_Paper": {"min": 3, "max": 40827, "mean": 2881.49, "std": 4767.85},
    "Delicassen": {"min": 3, "max": 47943, "mean": 1524.87, "std": 2820.11},
}


def load_and_verify_data(csv_path: str = LOCAL_CSV_PATH, strict_uci_check: bool = True) -> tuple[pd.DataFrame, np.ndarray]:
    """Load the 440-client UCI Wholesale Customers dataset and verify against UCI metadata."""
    if not os.path.exists(csv_path):
        print(f"Downloading dataset from {UCI_CSV_URL} ...")
        urllib.request.urlretrieve(UCI_CSV_URL, csv_path)

    df = pd.read_csv(csv_path)
    assert len(df) == 440, f"Expected 440 rows, got {len(df)}"
    assert not df.isna().any().any(), "Unexpected missing values found"

    channel_counts = df["Channel"].value_counts().to_dict()
    region_counts = df["Region"].value_counts().to_dict()
    assert channel_counts == {1: 298, 2: 142}, f"Unexpected Channel counts: {channel_counts}"
    assert region_counts == {3: 316, 1: 77, 2: 47}, f"Unexpected Region counts: {region_counts}"

    if strict_uci_check:
        for col, ref in UCI_REFERENCE_STATS.items():
            c_min = int(df[col].min())
            c_max = int(df[col].max())
            c_mean = float(df[col].mean())
            c_std = float(df[col].std(ddof=1))
            assert c_min == ref["min"], f"{col} min {c_min} != {ref['min']}"
            assert c_max == ref["max"], f"{col} max {c_max} != {ref['max']}"
            assert abs(c_mean - ref["mean"]) < 0.05, f"{col} mean {c_mean:.2f} != {ref['mean']}"
            assert abs(c_std - ref["std"]) < 0.05, f"{col} std {c_std:.2f} != {ref['std']}"

    # Region is unused; Channel (1 = Horeca, 2 = Retail) is withheld during clustering
    X_raw = df[FEATURE_COLS].copy()
    y_channel = df["Channel"].to_numpy(dtype=int)
    return X_raw, y_channel


def align_clusters_to_channel(
    y_true: np.ndarray, cluster_ids: np.ndarray
) -> tuple[np.ndarray, dict[int, int]]:
    """Name each discovered cluster after its most common Channel in y_true."""
    mapping: dict[int, int] = {}
    for cid in np.unique(cluster_ids):
        mask = cluster_ids == cid
        vals, counts = np.unique(y_true[mask], return_counts=True)
        mapping[int(cid)] = int(vals[np.argmax(counts)])
    y_pred = np.array([mapping[int(cid)] for cid in cluster_ids], dtype=int)
    return y_pred, mapping


def verify_math_and_worked_example() -> dict:
    """Verify Ward merge-cost identity (eq. 4) and the 5-point worked example (Section 3 & Appendix)."""
    rng = np.random.default_rng(0)
    A = rng.normal(size=(7, 4))
    B = rng.normal(loc=1.5, size=(4, 4))

    def sse(X: np.ndarray) -> float:
        return float(np.sum((X - X.mean(axis=0)) ** 2))

    delta_sse = sse(np.vstack([A, B])) - sse(A) - sse(B)
    delta_closed = (len(A) * len(B) / (len(A) + len(B))) * float(
        np.sum((A.mean(axis=0) - B.mean(axis=0)) ** 2)
    )
    assert np.isclose(delta_sse, delta_closed), "Ward identity mismatch"

    pts = np.array([[1.0], [2.0], [4.0], [8.0], [9.0]])
    Z_single = linkage(pts, method="single")
    Z_complete = linkage(pts, method="complete")
    Z_ward = linkage(pts, method="ward")

    return {
        "ward_identity_diff": abs(delta_sse - delta_closed),
        "five_point_single_heights": np.round(Z_single[:, 2], 4).tolist(),
        "five_point_complete_heights": np.round(Z_complete[:, 2], 4).tolist(),
        "five_point_ward_final_height": round(float(Z_ward[-1, 2]), 3),
    }


def run_full_dataset_analysis(X_raw: pd.DataFrame, y_channel: np.ndarray) -> dict:
    """Compute Section 4.1 & Section 6 statistics, Table 2, profiles, and Figures 2, 3, and 4."""
    raw_skew = [float(skew(X_raw[c], bias=False)) for c in FEATURE_COLS]

    X_std_only = StandardScaler().fit_transform(X_raw.to_numpy(dtype=float))
    X_log = np.log1p(X_raw.to_numpy(dtype=float))
    X_log_std = StandardScaler().fit_transform(X_log)
    log_std_skew = [float(skew(X_log_std[:, j], bias=False)) for j in range(len(FEATURE_COLS))]

    configs = [
        ("Log + standardize", "Ward", "ward", X_log_std),
        ("Log + standardize", "Average", "average", X_log_std),
        ("Log + standardize", "Complete", "complete", X_log_std),
        ("Log + standardize", "Single", "single", X_log_std),
        ("Standardize only", "Ward", "ward", X_std_only),
    ]

    table2_rows = []
    trees_log = {}
    ari_std_only = {}
    ari_log_std = {}

    for method in ["single", "complete", "average", "ward"]:
        Z_raw = linkage(X_std_only, method=method)
        c_raw = fcluster(Z_raw, t=2, criterion="maxclust")
        ari_std_only[method] = float(adjusted_rand_score(y_channel, c_raw))

        Z_log = linkage(X_log_std, method=method)
        trees_log[method] = Z_log
        c_log = fcluster(Z_log, t=2, criterion="maxclust")
        ari_log_std[method] = float(adjusted_rand_score(y_channel, c_log))

    for prep_label, link_label, method_key, X_mat in configs:
        Z = linkage(X_mat, method=method_key)
        cids = fcluster(Z, t=2, criterion="maxclust")
        counts = sorted([int(np.sum(cids == c)) for c in np.unique(cids)], reverse=True)
        ari = float(adjusted_rand_score(y_channel, cids))
        y_pred, _ = align_clusters_to_channel(y_channel, cids)
        acc = float(accuracy_score(y_channel, y_pred))
        table2_rows.append(
            {
                "preprocessing": prep_label,
                "linkage": link_label,
                "cluster_sizes": f"{counts[0]}/{counts[1]}",
                "ari": round(ari, 3),
                "matched_accuracy": round(acc, 3),
            }
        )

    # Largest-gap rule (eq. 6) and silhouette check on Ward tree
    Z_ward = trees_log["ward"]
    heights = Z_ward[:, 2]
    gaps = np.diff(heights)
    best_idx = int(np.argmax(gaps))
    k_hat = len(X_raw) - (best_idx + 1)

    sil_scores = {}
    for k_val in [2, 3, 10]:
        lbls = fcluster(Z_ward, t=k_val, criterion="maxclust")
        sil_scores[f"K={k_val}"] = round(float(silhouette_score(X_log_std, lbls)), 3)

    # Ward K=2 cluster profiles (medians and confusion matrix)
    ward_cids = fcluster(Z_ward, t=2, criterion="maxclust")
    y_ward_aligned, mapping = align_clusters_to_channel(y_channel, ward_cids)
    horeca_cid = [cid for cid, ch in mapping.items() if ch == 1][0]
    retail_cid = [cid for cid, ch in mapping.items() if ch == 2][0]

    horeca_mask = ward_cids == horeca_cid
    retail_mask = ward_cids == retail_cid

    medians_horeca = {c: float(X_raw.loc[horeca_mask, c].median()) for c in FEATURE_COLS}
    medians_retail = {c: float(X_raw.loc[retail_mask, c].median()) for c in FEATURE_COLS}
    median_ratios_retail_over_horeca = {
        c: round(medians_retail[c] / medians_horeca[c], 1) for c in FEATURE_COLS
    }

    cm = confusion_matrix(y_channel, y_ward_aligned, labels=[1, 2])
    matched_total = int(np.trace(cm))

    # ------------------------------------------------------------------
    # Figure 2: Four-panel dendrograms on log-standardized spending
    # ------------------------------------------------------------------
    set_link_color_palette(["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"])
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.6), dpi=220)
    for idx, (ax, (method, title_name)) in enumerate(
        zip(
            axes,
            [
                ("single", "Single"),
                ("complete", "Complete"),
                ("average", "Average"),
                ("ward", "Ward"),
            ],
        )
    ):
        Z = trees_log[method]
        cids = fcluster(Z, t=2, criterion="maxclust")
        counts = sorted([int(np.sum(cids == c)) for c in np.unique(cids)], reverse=True)
        ari_val = ari_log_std[method]
        cut_h = 0.5 * float(Z[-1, 2] + Z[-2, 2])
        dendrogram(
            Z,
            ax=ax,
            no_labels=True,
            color_threshold=cut_h,
            above_threshold_color="gray",
        )
        ax.axhline(cut_h, color="#444444", linestyle="--", linewidth=1.0)
        ax.set_title(
            f"{title_name}\nclusters {counts[0]} / {counts[1]}, ARI {ari_val:.2f}",
            fontsize=9.5,
            fontweight="bold",
        )
        if idx == 0:
            ax.set_ylabel("merge height", fontsize=8.5)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig("fig2_dendrograms.png")
    plt.close(fig)
    set_link_color_palette(None)

    # ------------------------------------------------------------------
    # Figure 3: Fresh raw vs ln(x+1) histograms & ARI bar chart
    # ------------------------------------------------------------------
    gray_tone = "#99a3ad"
    blue_tone = "#2b6cb0"

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), dpi=220)
    axes[0].hist(X_raw["Fresh"], bins=30, color=gray_tone, edgecolor="none")
    axes[0].set_title("Fresh spending (raw)", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("annual spending (m.u.)", fontsize=8.5)
    axes[0].set_ylabel("customers", fontsize=8.5)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    axes[1].hist(np.log1p(X_raw["Fresh"]), bins=25, color=blue_tone, edgecolor="none")
    axes[1].set_title("Fresh spending, ln(x + 1)", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("ln(1 + annual spending)", fontsize=8.5)
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)

    methods_order = ["single", "complete", "average", "ward"]
    x_pos = np.arange(len(methods_order))
    width = 0.38
    axes[2].bar(
        x_pos - width / 2,
        [ari_std_only[m] for m in methods_order],
        width,
        label="standardize only",
        color=gray_tone,
    )
    axes[2].bar(
        x_pos + width / 2,
        [ari_log_std[m] for m in methods_order],
        width,
        label="ln(x + 1), then standardize",
        color=blue_tone,
    )
    axes[2].axhline(0, color="black", linewidth=0.8)
    axes[2].set_xticks(x_pos)
    axes[2].set_xticklabels(["Single", "Complete", "Average", "Ward"], fontsize=8.5)
    axes[2].set_ylabel("ARI vs. Channel", fontsize=8.5)
    axes[2].set_title("Agreement with Channel (2 clusters)", fontsize=10, fontweight="bold")
    axes[2].legend(frameon=False, fontsize=8)
    axes[2].spines["top"].set_visible(False)
    axes[2].spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig("fig3_log_transform.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 4: Median category spending (log scale) & confusion matrix
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.8), dpi=220, gridspec_kw={"width_ratios": [1.55, 1]})
    x_cat = np.arange(len(FEATURE_COLS))
    w = 0.38
    axes[0].bar(
        x_cat - w / 2,
        [medians_horeca[c] for c in FEATURE_COLS],
        w,
        label=f"Horeca-like cluster (n={int(horeca_mask.sum())})",
        color="#d97a2b",
    )
    axes[0].bar(
        x_cat + w / 2,
        [medians_retail[c] for c in FEATURE_COLS],
        w,
        label=f"Retail-like cluster (n={int(retail_mask.sum())})",
        color=blue_tone,
    )
    axes[0].set_yscale("log")
    axes[0].set_xticks(x_cat)
    axes[0].set_xticklabels(DISPLAY_COLS, fontsize=8.5)
    axes[0].set_ylabel("median annual spending (log scale)", fontsize=8.5)
    axes[0].set_title(
        "Ward clusters differ mainly in Grocery, Milk, Detergents/Paper",
        fontsize=9.5,
        fontweight="bold",
    )
    axes[0].legend(frameon=False, fontsize=8)
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)

    heatmap_mat = np.array(
        [
            [cm[0, 1], cm[1, 1]],  # Retail-like cluster: [true Horeca=47, true Retail=131]
            [cm[0, 0], cm[1, 0]],  # Horeca-like cluster: [true Horeca=251, true Retail=11]
        ]
    )
    max_cell = int(heatmap_mat.max())
    axes[1].imshow(heatmap_mat, cmap="Blues", aspect="auto", vmin=0, vmax=max_cell)
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["Horeca", "Retail"], fontsize=8.5)
    axes[1].set_yticks([0, 1])
    axes[1].set_yticklabels(["Retail-like", "Horeca-like"], fontsize=8.5)
    axes[1].set_xlabel("true Channel (never shown to the method)", fontsize=8.5)
    axes[1].set_title("Ward, 2 clusters vs. Channel", fontsize=9.5, fontweight="bold")
    for r in range(2):
        for c in range(2):
            val = heatmap_mat[r, c]
            txt_color = "white" if val > max_cell * 0.45 else "#1a1a1a"
            axes[1].text(c, r, str(val), ha="center", va="center", color=txt_color, fontsize=11)
    plt.tight_layout()
    plt.savefig("fig4_clusters.png")
    plt.close(fig)

    return {
        "fresh_min": int(X_raw["Fresh"].min()),
        "fresh_max": int(X_raw["Fresh"].max()),
        "fresh_median": float(X_raw["Fresh"].median()),
        "raw_skew_range": [round(min(raw_skew), 2), round(max(raw_skew), 2)],
        "log_std_skew_range": [round(min(log_std_skew), 2), round(max(log_std_skew), 2)],
        "table2": table2_rows,
        "ward_final_merge_height": round(float(heights[-1]), 1),
        "ward_prev_merge_height": round(float(heights[-2]), 1),
        "largest_gap_k_hat": int(k_hat),
        "silhouette_scores": sil_scores,
        "cluster_sizes": {"Horeca_like": int(horeca_mask.sum()), "Retail_like": int(retail_mask.sum())},
        "confusion_matrix": {
            "Horeca_like_true_Horeca": int(cm[0, 0]),
            "Horeca_like_true_Retail": int(cm[1, 0]),
            "Retail_like_true_Horeca": int(cm[0, 1]),
            "Retail_like_true_Retail": int(cm[1, 1]),
            "total_matched": matched_total,
            "matched_accuracy_pct": round(matched_total / len(y_channel) * 100, 1),
        },
        "medians_horeca": medians_horeca,
        "medians_retail": medians_retail,
        "median_ratios_retail_over_horeca": median_ratios_retail_over_horeca,
    }


def predict_ward_cluster_then_label(
    X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, n_clusters: int
) -> np.ndarray:
    """Build Ward tree on unlabeled X_tr, cut at n_clusters, name by majority y_tr, assign by nearest mean."""
    Z_tr = linkage(X_tr, method="ward")
    tr_cids = fcluster(Z_tr, t=n_clusters, criterion="maxclust")
    _, mapping = align_clusters_to_channel(y_tr, tr_cids)

    unique_cids = sorted(mapping.keys())
    centroids = np.vstack([X_tr[tr_cids == cid].mean(axis=0) for cid in unique_cids])
    dists = np.linalg.norm(X_te[:, None, :] - centroids[None, :, :], axis=2)
    nearest_idx = np.argmin(dists, axis=1)
    return np.array([mapping[unique_cids[idx]] for idx in nearest_idx], dtype=int)


def run_out_of_sample_comparison(X_raw: pd.DataFrame, y_channel: np.ndarray) -> dict:
    """Compute Section 5 Table 1, save heldout_results.csv, and generate Figure 1 bar chart."""
    X_log = np.log1p(X_raw.to_numpy(dtype=float))
    outer_cv = StratifiedShuffleSplit(n_splits=20, test_size=0.20, random_state=0)

    # Exact kNN grid specified in Section 4.2
    k_candidates_knn = [1, 3, 5, 7, 9, 11, 15, 21]
    k_candidates_ward = list(range(2, 21))

    per_split_records = []
    acc_knn, acc_ward_cv, acc_ward_2, acc_maj = [], [], [], []
    knn_strict_wins = 0
    ward_ties_or_wins = 0

    # Small-label regime evaluation (6 to 40 labeled customers)
    label_budgets = [6, 10, 20, 30, 40]
    small_label_scores = {b: {"knn": [], "ward": []} for b in label_budgets}

    for split_idx, (train_idx, test_idx) in enumerate(outer_cv.split(X_log, y_channel)):
        X_tr_raw, X_te_raw = X_log[train_idx], X_log[test_idx]
        y_tr, y_te = y_channel[train_idx], y_channel[test_idx]

        # 5-fold inner CV with leak-free fold scaling
        inner_cv = StratifiedKFold(n_splits=5)
        knn_fold_scores = {k: [] for k in k_candidates_knn}
        ward_fold_scores = {K: [] for K in k_candidates_ward}

        for in_tr, in_val in inner_cv.split(X_tr_raw, y_tr):
            fold_scaler = StandardScaler()
            X_in_tr = fold_scaler.fit_transform(X_tr_raw[in_tr])
            X_in_val = fold_scaler.transform(X_tr_raw[in_val])
            y_in_tr, y_in_val = y_tr[in_tr], y_tr[in_val]

            for k in k_candidates_knn:
                clf = KNeighborsClassifier(n_neighbors=k)
                clf.fit(X_in_tr, y_in_tr)
                knn_fold_scores[k].append(accuracy_score(y_in_val, clf.predict(X_in_val)))

            for K in k_candidates_ward:
                preds_w = predict_ward_cluster_then_label(X_in_tr, y_in_tr, X_in_val, K)
                ward_fold_scores[K].append(accuracy_score(y_in_val, preds_w))

        best_k_knn = max(k_candidates_knn, key=lambda k: np.mean(knn_fold_scores[k]))
        best_K_ward = max(k_candidates_ward, key=lambda K: np.mean(ward_fold_scores[K]))

        outer_scaler = StandardScaler()
        X_tr = outer_scaler.fit_transform(X_tr_raw)
        X_te = outer_scaler.transform(X_te_raw)

        knn_clf = KNeighborsClassifier(n_neighbors=best_k_knn)
        knn_clf.fit(X_tr, y_tr)
        s_knn = float(accuracy_score(y_te, knn_clf.predict(X_te)))

        s_ward_cv = float(
            accuracy_score(y_te, predict_ward_cluster_then_label(X_tr, y_tr, X_te, best_K_ward))
        )
        s_ward_2 = float(
            accuracy_score(y_te, predict_ward_cluster_then_label(X_tr, y_tr, X_te, 2))
        )

        maj_label = int(np.bincount(y_tr).argmax())
        s_maj = float(accuracy_score(y_te, np.full_like(y_te, maj_label)))

        acc_knn.append(s_knn)
        acc_ward_cv.append(s_ward_cv)
        acc_ward_2.append(s_ward_2)
        acc_maj.append(s_maj)

        if s_knn > s_ward_cv + 1e-12:
            knn_strict_wins += 1
        else:
            ward_ties_or_wins += 1

        per_split_records.append(
            {
                "split": split_idx,
                "best_k_knn": best_k_knn,
                "best_K_ward": best_K_ward,
                "knn_acc": round(s_knn, 6),
                "ward_cv_acc": round(s_ward_cv, 6),
                "ward_k2_acc": round(s_ward_2, 6),
                "always_horeca_acc": round(s_maj, 6),
                "ward_tied_or_won": bool(s_ward_cv >= s_knn - 1e-12),
            }
        )

        # Small-label evaluation (6 to 40 labeled customers)
        Z_tr_full = linkage(X_tr, method="ward")
        for budget in label_budgets:
            sub_cv = StratifiedShuffleSplit(n_splits=1, train_size=budget, random_state=split_idx)
            sub_idx, _ = next(sub_cv.split(X_tr, y_tr))
            X_sub, y_sub = X_tr[sub_idx], y_tr[sub_idx]

            min_class_count = int(np.min(np.bincount(y_sub)[1:]))
            n_sub_splits = max(2, min(5, min_class_count))
            sub_kfold = StratifiedKFold(n_splits=n_sub_splits)

            max_k_sub = max(1, min(15, budget - (budget // n_sub_splits) - 1))
            k_sub_grid = [k for k in range(1, max_k_sub + 1, 2)] or [1]
            knn_sub_cv_scores = {k: [] for k in k_sub_grid}
            for s_tr, s_val in sub_kfold.split(X_sub, y_sub):
                for k in k_sub_grid:
                    clf_s = KNeighborsClassifier(n_neighbors=k)
                    clf_s.fit(X_sub[s_tr], y_sub[s_tr])
                    knn_sub_cv_scores[k].append(accuracy_score(y_sub[s_val], clf_s.predict(X_sub[s_val])))
            best_k_sub = max(k_sub_grid, key=lambda k: np.mean(knn_sub_cv_scores[k]))
            knn_sub = KNeighborsClassifier(n_neighbors=best_k_sub)
            knn_sub.fit(X_sub, y_sub)
            small_label_scores[budget]["knn"].append(
                float(accuracy_score(y_te, knn_sub.predict(X_te)))
            )

            K_sub_grid = list(range(2, min(11, budget + 1)))
            ward_sub_cv_scores = {K: [] for K in K_sub_grid}
            fallback_cls = int(np.bincount(y_sub).argmax())
            for s_tr, s_val in sub_kfold.split(X_sub, y_sub):
                for K in K_sub_grid:
                    cids_K = fcluster(Z_tr_full, t=K, criterion="maxclust")
                    _, s_map = align_clusters_to_channel(y_sub[s_tr], cids_K[sub_idx[s_tr]])
                    u_cids = sorted(np.unique(cids_K))
                    cents = np.vstack([X_tr[cids_K == c].mean(axis=0) for c in u_cids])
                    d_val = np.linalg.norm(X_sub[s_val][:, None, :] - cents[None, :, :], axis=2)
                    n_val = np.argmin(d_val, axis=1)
                    p_val = np.array([s_map.get(int(u_cids[i]), fallback_cls) for i in n_val])
                    ward_sub_cv_scores[K].append(accuracy_score(y_sub[s_val], p_val))
            best_K_sub = max(K_sub_grid, key=lambda K: np.mean(ward_sub_cv_scores[K]))
            cids_best = fcluster(Z_tr_full, t=best_K_sub, criterion="maxclust")
            _, sub_map = align_clusters_to_channel(y_sub, cids_best[sub_idx])
            u_cids_best = sorted(np.unique(cids_best))
            centroids_best = np.vstack([X_tr[cids_best == cid].mean(axis=0) for cid in u_cids_best])
            dists_best = np.linalg.norm(X_te[:, None, :] - centroids_best[None, :, :], axis=2)
            nearest_best = np.argmin(dists_best, axis=1)
            preds_sub_w = np.array([sub_map.get(int(u_cids_best[i]), fallback_cls) for i in nearest_best])
            small_label_scores[budget]["ward"].append(float(accuracy_score(y_te, preds_sub_w)))

    # Save per-split held-out accuracies to heldout_results.csv (referenced in Appendix)
    pd.DataFrame(per_split_records).to_csv("heldout_results.csv", index=False)

    means = [
        float(np.mean(acc_knn)),
        float(np.mean(acc_ward_cv)),
        float(np.mean(acc_ward_2)),
        float(np.mean(acc_maj)),
    ]
    sds = [
        float(np.std(acc_knn, ddof=1)),
        float(np.std(acc_ward_cv, ddof=1)),
        float(np.std(acc_ward_2, ddof=1)),
        float(np.std(acc_maj, ddof=1)),
    ]

    # ------------------------------------------------------------------
    # Figure 1: Held-out accuracy bar chart (20 random 80/20 splits)
    # ------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7.2, 3.3), dpi=220)
    labels = [
        "kNN\n(neighbors by CV)",
        "Ward tree\n(K by CV)",
        "Ward tree\n(K = 2)",
        "Always\nHoreca",
    ]
    colors = ["#9aa0a6", "#2364aa", "#7fa8d6", "#cfd4da"]
    x_idx = np.arange(len(labels))
    bars = ax.bar(
        x_idx,
        means,
        yerr=sds,
        width=0.56,
        color=colors,
        capsize=4,
        error_kw={"elinewidth": 1.1, "ecolor": "#222222"},
    )
    for bar, m, sd in zip(bars, means, sds):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            m + sd + 0.015,
            f"{m:.3f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color="#111111",
        )
    ax.set_ylim(0.5, 1.0)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("test accuracy", fontsize=8.5)
    ax.set_title("Held-out accuracy, 20 random 80/20 splits", fontsize=10, fontweight="bold")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    plt.savefig("fig1_heldout_accuracy.png")
    plt.close(fig)

    small_label_summary = {}
    max_gap_pts = 0.0
    for b in label_budgets:
        m_knn = float(np.mean(small_label_scores[b]["knn"])) * 100
        m_ward = float(np.mean(small_label_scores[b]["ward"])) * 100
        gap_pts = abs(m_knn - m_ward)
        max_gap_pts = max(max_gap_pts, gap_pts)
        small_label_summary[f"n_labeled={b}"] = {
            "knn_pct": round(m_knn, 1),
            "ward_pct": round(m_ward, 1),
            "abs_gap_pts": round(gap_pts, 2),
        }

    return {
        "n_splits": 20,
        "knn_strict_wins": knn_strict_wins,
        "ward_ties_or_wins": ward_ties_or_wins,
        "small_label_max_gap_pts": round(max_gap_pts, 2),
        "small_label_breakdown": small_label_summary,
        "table1": [
            {
                "method": "kNN (neighbors by CV)",
                "labels_used": "Every training label",
                "accuracy": round(means[0], 3),
                "sd": round(sds[0], 3),
                "splits_won": f"{knn_strict_wins} of 20",
            },
            {
                "method": "Ward tree (K by CV)",
                "labels_used": "Only to name clusters",
                "accuracy": round(means[1], 3),
                "sd": round(sds[1], 3),
                "splits_won": f"{ward_ties_or_wins} of 20",
            },
            {
                "method": "Ward tree (K = 2)",
                "labels_used": "Only to name clusters",
                "accuracy": round(means[2], 3),
                "sd": round(sds[2], 3),
                "splits_won": "—",
            },
            {
                "method": "Always predict Horeca",
                "labels_used": "Class counts only",
                "accuracy": round(means[3], 3),
                "sd": round(sds[3], 3),
                "splits_won": "—",
            },
        ],
    }


def main(strict_uci_check: bool = True) -> None:
    t0 = time.time()
    X_raw, y_channel = load_and_verify_data(strict_uci_check=strict_uci_check)

    math_checks = verify_math_and_worked_example()
    sec4_results = run_full_dataset_analysis(X_raw, y_channel)
    sec5_results = run_out_of_sample_comparison(X_raw, y_channel)

    elapsed = round(time.time() - t0, 2)
    output = {
        "runtime_seconds": elapsed,
        "math_and_worked_example": math_checks,
        "section4_and_6_implementation": sec4_results,
        "section5_comparison": sec5_results,
    }

    with open("results.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"Completed analysis in {elapsed}s. Saved heldout_results.csv, results.json, and Figures 1-4.")

    print("\n--- Section 3 & Appendix: Math & 5-Point Verification ---")
    print(f"  Ward identity |SSE diff - closed form|: {math_checks['ward_identity_diff']:.2e}")
    print(f"  5-point Single heights:   {math_checks['five_point_single_heights']}")
    print(f"  5-point Complete heights: {math_checks['five_point_complete_heights']}")
    print(f"  5-point Ward final merge: {math_checks['five_point_ward_final_height']}")

    print("\n--- Section 4 & 6: Dataset, Skewness, Silhouette & Profiles ---")
    print(f"  Fresh range: {sec4_results['fresh_min']} to {sec4_results['fresh_max']} m.u. (median {sec4_results['fresh_median']:.0f})")
    print(f"  Skewness before log: {sec4_results['raw_skew_range']} -> after log+std: {sec4_results['log_std_skew_range']}")
    print(f"  Ward final merges: {sec4_results['ward_prev_merge_height']} -> {sec4_results['ward_final_merge_height']} (largest-gap K_hat = {sec4_results['largest_gap_k_hat']})")
    print(f"  Silhouette scores: {sec4_results['silhouette_scores']}")
    cm = sec4_results["confusion_matrix"]
    print(
        f"  Confusion matrix: Horeca-like ({cm['Horeca_like_true_Horeca']} Horeca, {cm['Horeca_like_true_Retail']} Retail) | "
        f"Retail-like ({cm['Retail_like_true_Horeca']} Horeca, {cm['Retail_like_true_Retail']} Retail) -> "
        f"{cm['total_matched']}/440 ({cm['matched_accuracy_pct']}%)"
    )

    print("\n--- Table 1 (Report Page 4): Held-Out Accuracy (20 Stratified 80/20 Splits) ---")
    for row in sec5_results["table1"]:
        print(
            f"  {row['method']:<24} | Acc = {row['accuracy']:.3f} | SD = {row['sd']:.3f} | Splits = {row['splits_won']}"
        )
    print(f"  Small-label (6-40) max gap: {sec5_results['small_label_max_gap_pts']} pts")

    print("\n--- Table 2 (Report Page 5): Two-Cluster Cuts ---")
    for row in sec4_results["table2"]:
        print(
            f"  {row['preprocessing']:<18} | {row['linkage']:<9} | "
            f"{row['cluster_sizes']:<7} | ARI = {row['ari']:+.3f} | Acc = {row['matched_accuracy']:.3f}"
        )


if __name__ == "__main__":
    main()
