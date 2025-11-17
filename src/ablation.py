from __future__ import annotations
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier

from src.xai_analysis import compute_shap_importance_for_ranking


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _ci95(vals: np.ndarray) -> tuple[float, float]:
    """95% CI using t distribution."""
    from scipy import stats  
    v = np.asarray(vals, float)
    n = len(v)
    if n < 2:
        return (np.nan, np.nan)
    tcrit = stats.t.ppf(0.975, df=n - 1)
    se = np.std(v, ddof=1) / np.sqrt(n)
    return float(np.mean(v) - tcrit * se), float(np.mean(v) + tcrit * se)


def _reduce_scores(scores: dict) -> dict:
    out = {}
    for k in ["test_roc_auc", "test_ap", "test_f1", "test_bacc", "test_acc"]:
        v = scores[k]
        mu, sd = float(np.mean(v)), float(np.std(v, ddof=1))
        lo, hi = _ci95(v)
        out.update({
            f"{k}_mean": mu,
            f"{k}_std": sd,
            f"{k}_ci_lo": lo,
            f"{k}_ci_hi": hi
        })
    return out


def _subset_by_names(X, names, all_cols):
    """Handles np.array or DataFrame X; returns np.array and the used names."""
    if hasattr(X, "loc"):
        return X[names].values, names
    idx = [all_cols.index(c) for c in names]
    return X[:, idx], names


def _make_voting(weights=(1, 1, 1), drop=None):
    ests = []
    if drop != "lr":
        ests.append(("lr", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)))
    if drop != "svc":
        ests.append(("svc", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42)))
    if drop != "sgd":
        ests.append(("sgd", SGDClassifier(loss="log_loss", max_iter=1000, class_weight="balanced", random_state=42)))
    if drop is None:
        return VotingClassifier(estimators=ests, voting="soft", weights=list(weights))
    return VotingClassifier(estimators=ests, voting="soft")


def _make_stacking(drop=None):
    base = []
    if drop != "lr":
        base.append(("lr", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)))
    if drop != "svc":
        base.append(("svc", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42)))
    if drop != "sgd":
        base.append(("sgd", SGDClassifier(loss="log_loss", max_iter=1000, class_weight="balanced", random_state=42)))
    meta = LogisticRegression(max_iter=1000, random_state=42)
    return StackingClassifier(estimators=base, final_estimator=meta, passthrough=True, cv=5)


def _model_zoo_for_ablation(catboost_estimator):
    """Return unfitted estimators to be cloned inside CV."""
    return {
        "CatBoost": catboost_estimator,  
        "SVM_RBF": make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42)),
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        "SGD_log": make_pipeline(StandardScaler(), SGDClassifier(loss="log_loss", max_iter=1000, class_weight="balanced", random_state=42)),
        "kNN_5": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "RF_100": RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1),

        **{f"Voting_w{w}": _make_voting(weights=w) for w in [
            (1,1,1), (2,1,1), (1,2,1), (1,1,2), (3,1,1), (1,3,1), (1,1,3),
            (2,2,1), (2,1,2), (1,2,2)
        ]},

        "Voting_drop_lr":  _make_voting(drop="lr"),
        "Voting_drop_svc": _make_voting(drop="svc"),
        "Voting_drop_sgd": _make_voting(drop="sgd"),

        "Stacking_full":     _make_stacking(drop=None),
        "Stacking_drop_lr":  _make_stacking(drop="lr"),
        "Stacking_drop_svc": _make_stacking(drop="svc"),
        "Stacking_drop_sgd": _make_stacking(drop="sgd"),
    }


def run_ablation_study(
    X_train,
    y_train,
    feature_names: list[str],
    catboost_estimator,
    output_dir: str = "output",
    topk_list: list[int] = (5, 10, 15, 20),
    cv_splits: int = 10,
    random_state: int = 42,
) -> dict:
    """
    Runs the full ablation study and writes CSVs + figures to `output_dir`.

    Returns dict with paths to:
      - ablation_cv_summary.csv
      - ablation_cv_folds.csv
      - ablation_bar_best_per_featureset.png
      - ablation_shap_topk_curve.png (if SHAP_topk present)
      - ablation_voting_heatmap_wsgd*.png (if voting grid present)
    """
    _ensure_dir(output_dir)


    all_features = feature_names
    feat_mean  = [f for f in all_features if f.endswith("_mean")]
    feat_se    = [f for f in all_features if f.endswith("_se")]
    feat_worst = [f for f in all_features if f.endswith("_worst")]

    feature_sets_named = {
        "ALL": all_features,
        "MEAN_only": feat_mean,
        "SE_only": feat_se,
        "WORST_only": feat_worst,
    }

    shap_rank = compute_shap_importance_for_ranking(
        model=catboost_estimator,
        X_train=X_train,
        feature_names=feature_names,
        background_size=200,
        random_state=random_state
    )
    for k in topk_list:
        feature_sets_named[f"SHAP_top{k}"] = shap_rank.index.tolist()[:k]

    cv = StratifiedKFold(n_splits=cv_splits, shuffle=True, random_state=random_state)
    scoring = {
        "roc_auc": "roc_auc",
        "ap": "average_precision",
        "f1": "f1",
        "bacc": "balanced_accuracy",
        "acc": "accuracy",
    }

    models_for_ablation = _model_zoo_for_ablation(catboost_estimator)
    rows_summary, rows_folds = [], []

    for fs_name, fs_cols in feature_sets_named.items():
        Xtr_fs, _ = _subset_by_names(X_train, fs_cols, all_features)

        for mdl_name, mdl in models_for_ablation.items():
            scores = cross_validate(
                clone(mdl), Xtr_fs, y_train,
                cv=cv, scoring=scoring, n_jobs=-1, return_estimator=False
            )
            summary = _reduce_scores(scores)
            rows_summary.append({"FeatureSet": fs_name, "Model": mdl_name, **summary})

            n = len(scores["test_roc_auc"])
            for i in range(n):
                rows_folds.append({
                    "FeatureSet": fs_name, "Model": mdl_name, "Fold": i + 1,
                    "ROC_AUC": float(scores["test_roc_auc"][i]),
                    "PR_AUC":  float(scores["test_ap"][i]),
                    "F1":      float(scores["test_f1"][i]),
                    "BACC":    float(scores["test_bacc"][i]),
                    "ACC":     float(scores["test_acc"][i]),
                })

    df_ablation = pd.DataFrame(rows_summary).sort_values(
        ["FeatureSet", "test_roc_auc_mean"], ascending=[True, False]
    )
    df_folds = pd.DataFrame(rows_folds)

    p_summary = os.path.join(output_dir, "ablation_cv_summary.csv")
    p_folds   = os.path.join(output_dir, "ablation_cv_folds.csv")
    df_ablation.to_csv(p_summary, index=False)
    df_folds.to_csv(p_folds, index=False)


    paths = {"summary_csv": p_summary, "folds_csv": p_folds}

    best_per_fs = df_ablation.sort_values("test_roc_auc_mean", ascending=False)\
                             .groupby("FeatureSet").head(1)
    plt.figure(figsize=(9, 5))
    x = np.arange(len(best_per_fs))
    y = best_per_fs["test_roc_auc_mean"].values
    yerr = np.vstack([
        best_per_fs["test_roc_auc_mean"].values - best_per_fs["test_roc_auc_ci_lo"].values,
        best_per_fs["test_roc_auc_ci_hi"].values - best_per_fs["test_roc_auc_mean"].values
    ])
    plt.bar(x, y)
    plt.errorbar(x, y, yerr=yerr, fmt="none", capsize=4)
    plt.xticks(x, best_per_fs["FeatureSet"].values, rotation=30, ha="right")
    plt.ylabel("ROC AUC (mean ± 95% CI)")
    plt.title("Best model per feature set")
    plt.tight_layout()
    p_bar = os.path.join(output_dir, "ablation_bar_best_per_featureset.png")
    plt.savefig(p_bar, dpi=300)
    plt.close()
    paths["bar_best_per_featureset"] = p_bar

    rows = []
    for name in [f"SHAP_top{k}" for k in topk_list]:
        g = df_ablation[df_ablation["FeatureSet"] == name]
        if g.empty:
            continue
        best = g.sort_values("test_roc_auc_mean", ascending=False).iloc[0]
        k = int(name.split("top")[-1])
        rows.append((k, best["Model"], best["test_roc_auc_mean"], best["test_roc_auc_ci_lo"], best["test_roc_auc_ci_hi"]))
    if rows:
        ks, mdl_names, means, los, his = zip(*rows)
        plt.figure(figsize=(7, 4))
        plt.plot(ks, means, marker="o")
        plt.fill_between(ks, los, his, alpha=0.2)
        for k_, m_, v_ in zip(ks, mdl_names, means):
            plt.text(k_, v_, m_, fontsize=8, ha="center", va="bottom")
        plt.xlabel("k (SHAP top-k features)")
        plt.ylabel("ROC AUC (mean ± 95% CI)")
        plt.title("SHAP-informed feature selection")
        plt.tight_layout()
        p_line = os.path.join(output_dir, "ablation_shap_topk_curve.png")
        plt.savefig(p_line, dpi=300)
        plt.close()
        paths["line_shap_topk"] = p_line

    vw = df_ablation[(df_ablation["FeatureSet"] == "ALL") & (df_ablation["Model"].str.startswith("Voting_w"))].copy()
    if not vw.empty:
        def _parse_w(s):
            s = s.replace("Voting_w", "").strip("()")
            a, b, c = s.split(",")
            return int(a), int(b), int(c)
        vw[["w_lr", "w_svc", "w_sgd"]] = list(vw["Model"].apply(_parse_w))
        for fixed_sgd in sorted(vw["w_sgd"].unique()):
            sub = vw[vw["w_sgd"] == fixed_sgd]
            if sub.empty:
                continue
            pivot = sub.pivot_table(index="w_lr", columns="w_svc", values="test_roc_auc_mean", aggfunc="max")
            plt.figure(figsize=(6, 5))
            plt.imshow(pivot.values, aspect="auto")
            plt.colorbar(label="ROC AUC (mean)")
            plt.xticks(range(pivot.shape[1]), pivot.columns)
            plt.yticks(range(pivot.shape[0]), pivot.index)
            plt.xlabel("w_svc")
            plt.ylabel("w_lr")
            plt.title(f"Voting ROC AUC heatmap (w_sgd={fixed_sgd})")
            plt.tight_layout()
            p_hm = os.path.join(output_dir, f"ablation_voting_heatmap_wsgd{fixed_sgd}.png")
            plt.savefig(p_hm, dpi=300)
            plt.close()
            paths.setdefault("voting_heatmaps", []).append(p_hm)

    return paths
