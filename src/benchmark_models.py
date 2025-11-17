from __future__ import annotations
import os
import json
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import warnings

pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_colwidth", None)

warnings.filterwarnings("ignore", category=UserWarning, module="pytorch_tabnet")
warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn.pipeline")

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    balanced_accuracy_score, average_precision_score,
    roc_auc_score, roc_curve, auc, confusion_matrix
)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.base import BaseEstimator, ClassifierMixin

from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, VotingClassifier, StackingClassifier

HAS_CATBOOST = True
try:
    from catboost import CatBoostClassifier
except Exception:
    HAS_CATBOOST = False

HAS_TABNET = True
try:
    import torch  
    from pytorch_tabnet.tab_model import TabNetClassifier
except Exception:
    HAS_TABNET = False

HAS_SCIPY = True
try:
    from scipy import stats
except Exception:
    HAS_SCIPY = False

from src.data_preparation import load_and_prepare_data

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def plot_roc_auc(model, X_test, y_test, model_name: str, out_dir="output"):
    """Robust ROC plotter (works with predict_proba or decision_function)."""
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_score = model.decision_function(X_test)
    else:
        raise AttributeError(f"{model_name} has neither predict_proba nor decision_function.")

    fpr, tpr, _ = roc_curve(y_test, y_score)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], "k--")
    plt.xlabel("False positive rate")
    plt.ylabel("True positive rate")
    plt.title(f"ROC curve — {model_name}")
    plt.legend()
    ensure_dir(out_dir)
    safe = (
        model_name.lower()
        .replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("/", "_")
    )
    plt.savefig(os.path.join(out_dir, f"roc_{safe}.png"), bbox_inches="tight")
    plt.close()
    return roc_auc


def evaluate_on_test(model, X_test, y_test, model_name: str) -> dict:
    """Full test metrics including balanced accuracy, ROC/PR-AUC if available, and confusion matrix."""
    y_pred = model.predict(X_test)
    res = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "BalancedAccuracy": balanced_accuracy_score(y_test, y_pred),
    }

    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_score = model.decision_function(X_test)
    else:
        y_score = None

    if y_score is not None:
        res["ROC_AUC"] = roc_auc_score(y_test, y_score)
        res["PR_AUC"] = average_precision_score(y_test, y_score)
    else:
        res["ROC_AUC"] = float("nan")
        res["PR_AUC"] = float("nan")

    res["ConfusionMatrix"] = confusion_matrix(y_test, y_pred).tolist()
    return res


def _roc_auc_scorer(est, X, y):
    proba = est.predict_proba(X)[:, 1]
    return roc_auc_score(y, proba)

def _ap_scorer(est, X, y):
    proba = est.predict_proba(X)[:, 1]
    return average_precision_score(y, proba)

def _f1_scorer(est, X, y):
    y_pred = est.predict(X)
    return f1_score(y, y_pred)

def _bacc_scorer(est, X, y):
    y_pred = est.predict(X)
    return balanced_accuracy_score(y, y_pred)

def _acc_scorer(est, X, y):
    y_pred = est.predict(X)
    return accuracy_score(y, y_pred)

def _prec_scorer(est, X, y):
    y_pred = est.predict(X)
    return precision_score(y, y_pred)

def _rec_scorer(est, X, y):
    y_pred = est.predict(X)
    return recall_score(y, y_pred)


def ci95(values: np.ndarray) -> tuple[float, float]:
    xs = np.asarray(values, dtype=float)
    n = len(xs)
    if n < 2:
        return (np.nan, np.nan)
    if HAS_SCIPY:
        tcrit = stats.t.ppf(0.975, df=n - 1)
    else:
        tcrit = 1.96
    se = np.std(xs, ddof=1) / np.sqrt(n)
    half = tcrit * se
    return float(np.mean(xs) - half), float(np.mean(xs) + half)


if HAS_TABNET:
    class TabNetSklearnWrapper(BaseEstimator, ClassifierMixin):
        """Sklearn-compatible wrapper for TabNetClassifier with fit-only params stored in __init__."""
        def __init__(
            self,
            n_d=16, n_a=16, n_steps=3, gamma=1.5,
            n_independent=2, n_shared=2,
            lambda_sparse=1e-4, momentum=0.8,
            optimizer_fn=None, optimizer_params=None,
            seed=42, device_name="cpu", verbose=0,
            # fit-only params:
            max_epochs=200, batch_size=256, virtual_batch_size=128, patience=None
        ):
            self.n_d = n_d
            self.n_a = n_a
            self.n_steps = n_steps
            self.gamma = gamma
            self.n_independent = n_independent
            self.n_shared = n_shared
            self.lambda_sparse = lambda_sparse
            self.momentum = momentum
            self.optimizer_fn = optimizer_fn
            self.optimizer_params = optimizer_params
            self.seed = seed
            self.device_name = device_name
            self.verbose = verbose

            self.max_epochs = max_epochs
            self.batch_size = batch_size
            self.virtual_batch_size = virtual_batch_size
            self.patience = patience

            self._clf = None

        def fit(self, X, y):
            import torch
            opt_fn = self.optimizer_fn or torch.optim.Adam
            self._clf = TabNetClassifier(
                n_d=self.n_d, n_a=self.n_a, n_steps=self.n_steps, gamma=self.gamma,
                n_independent=self.n_independent, n_shared=self.n_shared,
                lambda_sparse=self.lambda_sparse, momentum=self.momentum,
                optimizer_fn=opt_fn, optimizer_params=(self.optimizer_params or dict(lr=2e-3)),
                seed=self.seed, device_name=self.device_name, verbose=self.verbose
            )
            fit_kwargs = dict(
                max_epochs=self.max_epochs,
                batch_size=self.batch_size,
                virtual_batch_size=self.virtual_batch_size,
            )
            if self.patience is not None:
                fit_kwargs["patience"] = self.patience

            self._clf.fit(X, y, **fit_kwargs)
            return self

        def predict_proba(self, X):
            return self._clf.predict_proba(X)

        def predict(self, X):
            return self._clf.predict(X)

        def get_params(self, deep=True):
            return {
                "n_d": self.n_d, "n_a": self.n_a, "n_steps": self.n_steps, "gamma": self.gamma,
                "n_independent": self.n_independent, "n_shared": self.n_shared,
                "lambda_sparse": self.lambda_sparse, "momentum": self.momentum,
                "optimizer_fn": self.optimizer_fn, "optimizer_params": self.optimizer_params,
                "seed": self.seed, "device_name": self.device_name, "verbose": self.verbose,
                "max_epochs": self.max_epochs, "batch_size": self.batch_size,
                "virtual_batch_size": self.virtual_batch_size, "patience": self.patience
            }

        def set_params(self, **params):
            for k, v in params.items():
                setattr(self, k, v)
            return self



def build_models_dict() -> dict:
    """Build comparable model set with proper scaling where needed."""
    models = {
        "Logistic Regression": make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
        ),
        "SVM (RBF)": make_pipeline(
            StandardScaler(),
            SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42)
        ),
        "SGD (log_loss)": make_pipeline(
            StandardScaler(),
            SGDClassifier(loss="log_loss", max_iter=1000, class_weight="balanced", random_state=42)
        ),
        "kNN (k=5)": make_pipeline(
            StandardScaler(),
            KNeighborsClassifier(n_neighbors=5)
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1
        ),

        "MLP (sklearn)": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(128, 64),
                activation="relu",
                batch_size=32,
                max_iter=500,
                random_state=42
            )
        ),

        "Voting (soft)": VotingClassifier(
            estimators=[
                ("lr", make_pipeline(StandardScaler(),
                                     LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))),
                ("svc", make_pipeline(StandardScaler(),
                                      SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42))),
                ("sgd", make_pipeline(StandardScaler(),
                                      SGDClassifier(loss="log_loss", max_iter=1000,
                                                    class_weight="balanced", random_state=42))),
            ],
            voting="soft"
        ),
        "Stacking": StackingClassifier(
            estimators=[
                ("lr", make_pipeline(StandardScaler(),
                                     LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))),
                ("svc", make_pipeline(StandardScaler(),
                                      SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42))),
                ("sgd", make_pipeline(StandardScaler(),
                                      SGDClassifier(loss="log_loss", max_iter=1000,
                                                    class_weight="balanced", random_state=42))),
            ],
            final_estimator=LogisticRegression(max_iter=1000, random_state=42),
            passthrough=True,
            cv=5
        ),
    }

    if HAS_CATBOOST:
        models["CatBoost"] = CatBoostClassifier(verbose=0, random_state=42, auto_class_weights="Balanced")
    else:
        print("CatBoost not installed — skipping CatBoost baseline (pip install catboost).")

    if HAS_TABNET:
        tabnet_est = TabNetSklearnWrapper(
            n_d=16, n_a=16, n_steps=3, gamma=1.5,
            n_independent=2, n_shared=2,
            lambda_sparse=1e-4, momentum=0.8,
            optimizer_fn=None, optimizer_params=None,
            seed=42, device_name="cpu", verbose=0,
            max_epochs=200, batch_size=256, virtual_batch_size=128, patience=None
        )
        models["TabNet"] = make_pipeline(
            FunctionTransformer(lambda X: X.astype(np.float32), accept_sparse=False),
            tabnet_est
        )
    else:
        print("pytorch-tabnet/torch not installed — skipping TabNet (pip install pytorch-tabnet torch).")

    return models


def cv_benchmark(models_dict: dict, X, y, n_splits: int = 10, out_dir: str = "output") -> pd.DataFrame:
    """Run stratified k-fold CV for all models and save mean±std±95%CI and per-fold results."""
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

    scoring = {
        "roc_auc": _roc_auc_scorer,
        "ap": _ap_scorer,
        "f1": _f1_scorer,
        "bacc": _bacc_scorer,
        "acc": _acc_scorer,
        "prec": _prec_scorer,
        "rec": _rec_scorer,
    }

    ensure_dir(out_dir)
    rows_summary = []
    rows_folds = []  

    for name, est in models_dict.items():
        print(f"CV: {name}")
        scores = cross_validate(
            est, X, y, cv=cv, scoring=scoring, n_jobs=-1,
            return_train_score=False, error_score="raise", return_estimator=False
        )

        n = len(scores["test_roc_auc"])
        for i in range(n):
            rows_folds.append({
                "Model": name, "Fold": i + 1,
                "ROC_AUC": float(scores["test_roc_auc"][i]),
                "PR_AUC": float(scores["test_ap"][i]),
                "F1": float(scores["test_f1"][i]),
                "BalancedAcc": float(scores["test_bacc"][i]),
                "Accuracy": float(scores["test_acc"][i]),
                "Precision": float(scores["test_prec"][i]),
                "Recall": float(scores["test_rec"][i]),
            })

        def pack(metric_key):
            vals = scores[metric_key]
            mu = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1))
            lo, hi = ci95(vals)
            return mu, sd, float(lo), float(hi)

        mu_auc, sd_auc, lo_auc, hi_auc = pack("test_roc_auc")
        mu_ap, sd_ap, lo_ap, hi_ap = pack("test_ap")
        mu_f1, sd_f1, lo_f1, hi_f1 = pack("test_f1")
        mu_ba, sd_ba, lo_ba, hi_ba = pack("test_bacc")
        mu_acc, sd_acc, lo_acc, hi_acc = pack("test_acc")
        mu_pr, sd_pr, lo_pr, hi_pr = pack("test_prec")
        mu_rec, sd_rec, lo_rec, hi_rec = pack("test_rec")

        rows_summary.append({
            "Model": name,
            "ROC AUC (mean)": mu_auc, "ROC AUC (std)": sd_auc, "ROC AUC (95% CI lo)": lo_auc, "ROC AUC (95% CI hi)": hi_auc,
            "PR-AUC (mean)": mu_ap, "PR-AUC (std)": sd_ap, "PR-AUC (95% CI lo)": lo_ap, "PR-AUC (95% CI hi)": hi_ap,
            "F1 (mean)": mu_f1, "F1 (std)": sd_f1, "F1 (95% CI lo)": lo_f1, "F1 (95% CI hi)": hi_f1,
            "Balanced Acc. (mean)": mu_ba, "Balanced Acc. (std)": sd_ba, "Balanced Acc. (95% CI lo)": lo_ba, "Balanced Acc. (95% CI hi)": hi_ba,
            "Accuracy (mean)": mu_acc, "Accuracy (std)": sd_acc, "Accuracy (95% CI lo)": lo_acc, "Accuracy (95% CI hi)": hi_acc,
            "Precision (mean)": mu_pr, "Precision (std)": sd_pr, "Precision (95% CI lo)": lo_pr, "Precision (95% CI hi)": hi_pr,
            "Recall (mean)": mu_rec, "Recall (std)": sd_rec, "Recall (95% CI lo)": lo_rec, "Recall (95% CI hi)": hi_rec,
        })

    df_folds = pd.DataFrame(rows_folds)
    df_folds.to_csv(os.path.join(out_dir, "cv_folds.csv"), index=False)

    df_summary = pd.DataFrame(rows_summary).sort_values("ROC AUC (mean)", ascending=False)
    df_summary.to_csv(os.path.join(out_dir, "cv_summary.csv"), index=False)

    print("\n Stratified 10-fold CV (mean ± std; 95% CI)")
    print(df_summary[[
        "Model","ROC AUC (mean)","ROC AUC (std)","F1 (mean)","F1 (std)",
        "Balanced Acc. (mean)","Balanced Acc. (std)","Accuracy (mean)","Accuracy (std)"
    ]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    return df_summary


def compare_catboost_vs_baselines(folds_csv="output/cv_folds.csv", out_path="output/stats_tests.csv"):
    df = pd.read_csv(folds_csv)
    if "CatBoost" not in df["Model"].unique():
        print("CatBoost not available — skipping statistical tests.")
        return None

    baselines = [m for m in df["Model"].unique() if m != "CatBoost"]
    metrics = ["ROC_AUC", "PR_AUC", "F1", "BalancedAcc", "Accuracy", "Precision", "Recall"]

    rows = []
    for b in baselines:
        for metric in metrics:
            df_cb = df[df["Model"] == "CatBoost"][["Fold", metric]].rename(columns={metric: "CatBoost"})
            df_ba = df[df["Model"] == b][["Fold", metric]].rename(columns={metric: "Baseline"})
            merged = pd.merge(df_cb, df_ba, on="Fold", how="inner").sort_values("Fold")
            if merged.empty:
                continue

            diff = merged["CatBoost"] - merged["Baseline"]
            n = len(diff)
            mean_diff = float(diff.mean())
            sd_diff = float(diff.std(ddof=1))

            if n >= 2:
                if HAS_SCIPY:
                    tcrit = stats.t.ppf(0.975, df=n - 1)
                else:
                    tcrit = 1.96
                se = sd_diff / np.sqrt(n) if sd_diff > 0 else np.nan
                ci_lo = float(mean_diff - tcrit * se) if se == se else np.nan
                ci_hi = float(mean_diff + tcrit * se) if se == se else np.nan
            else:
                ci_lo = ci_hi = np.nan

            if HAS_SCIPY and n >= 2:
                tstat, p_t = stats.ttest_rel(merged["CatBoost"], merged["Baseline"])
                try:
                    wstat, p_w = stats.wilcoxon(merged["CatBoost"], merged["Baseline"], zero_method="wilcox", alternative="two-sided")
                except Exception:
                    wstat, p_w = np.nan, np.nan
            else:
                tstat = p_t = wstat = p_w = np.nan

            dz = mean_diff / (sd_diff if sd_diff > 0 else np.nan)

            rows.append({
                "Baseline": b, "Metric": metric,
                "n_folds": n,
                "MeanDiff (CatBoost - Baseline)": mean_diff,
                "95%CI lo": ci_lo, "95%CI hi": ci_hi,
                "Paired t (t)": tstat, "Paired t (p)": p_t,
                "Wilcoxon (W)": wstat, "Wilcoxon (p)": p_w,
                "Effect size dz": dz,
            })

    out = pd.DataFrame(rows)
    ensure_dir(os.path.dirname(out_path) or ".")
    out.to_csv(out_path, index=False)
    if not out.empty:
        print("\n CatBoost vs. baselines — fold-wise paired tests")
        print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return out



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=None, help="Path to CSV (optional; default handled by loader)")
    args = parser.parse_args()

    np.random.seed(42)

    print("Loading data...")
    if args.data is not None:
        df, X_train, X_test, y_train, y_test, _ = load_and_prepare_data(path=args.data)
    else:
        df, X_train, X_test, y_train, y_test, _ = load_and_prepare_data()
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")

    models = build_models_dict()

    df_cv = cv_benchmark(models, X_train, y_train, n_splits=10, out_dir="output")

    compare_catboost_vs_baselines("output/cv_folds.csv", "output/stats_tests.csv")

    best_name = df_cv.iloc[0]["Model"]
    print(f"\nBest model by CV ROC AUC: {best_name}")

    fresh_models = build_models_dict()
    best_model = fresh_models[best_name]
    best_model.fit(X_train, y_train)

    test_metrics = evaluate_on_test(best_model, X_test, y_test, best_name)

    try:
        roc_auc_val = plot_roc_auc(best_model, X_test, y_test, best_name, out_dir="output")
        test_metrics["ROC_AUC_plot"] = (
            f"output/roc_{best_name.lower().replace(' ', '_').replace('(', '').replace(')', '').replace('/', '_')}.png"
        )
    except AttributeError:
        roc_auc_val = float("nan")

    ensure_dir("output")
    df_cv.to_csv("output/cv_summary.csv", index=False)
    with open("output/test_metrics.json", "w") as f:
        json.dump(test_metrics, f, indent=2)
    with open("output/best_config.txt", "w") as f:
        f.write(f"Best CV model: {best_name}\n")
    joblib.dump(best_model, "output/best_model.joblib")

    print("\nSaved: output/cv_summary.csv, output/cv_folds.csv, output/stats_tests.csv, output/test_metrics.json, output/best_config.txt, output/best_model.joblib")
    if not np.isnan(roc_auc_val):
        print("Saved: ROC curve plot in output/")

    print("\nHeld-out test set (final model)")
    for k in ["Accuracy", "Precision", "Recall", "F1", "BalancedAccuracy", "ROC_AUC", "PR_AUC"]:
        v = test_metrics.get(k, float("nan"))
        if isinstance(v, float):
            print(f"{k}: {v:.4f}")
        else:
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()
