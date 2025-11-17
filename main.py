import os
import time
import math
import tempfile
import pathlib
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
)

from src.data_preparation import load_and_prepare_data
from src.visualization import plot_histograms, plot_correlation_matrix, plot_confusion_matrix
from src.model_training import (
    optimize_random_forest, optimize_knn, optimize_svm, save_model,
    train_catboost, train_voting_classifier, train_stacking_classifier
)
from src.model_evaluation import evaluate_model, plot_roc_auc
from src.stat_tests import get_scores, delong_test_with_ci, paired_ttest_cv

from src.xai_analysis import plot_feature_importance, explain_with_shap_expanded

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

try:
    from sklearn.neural_network import MLPClassifier
    HAS_MLP = True
except Exception:
    HAS_MLP = False

try:
    from pytorch_tabnet.tab_model import TabNetClassifier
    HAS_TABNET = True
except Exception:
    HAS_TABNET = False



def _compute_roc_auc(model, X_test, y_test):
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_score = model.decision_function(X_test)
    else:
        return None
    return float(roc_auc_score(y_test, y_score))


def plot_pr_curve(model, X_test, y_test, model_name):
    """Rysuje PR-curve i zwraca Average Precision (PR_AUC)."""
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_score = model.decision_function(X_test)
    else:
        print(f"{model_name} has no predict_proba/decision_function — PR skipped.")
        return None

    precision, recall, _ = precision_recall_curve(y_test, y_score)
    pr_auc = average_precision_score(y_test, y_score)

    plt.figure()
    plt.plot(recall, precision, label=f"AP = {pr_auc:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision–Recall curve — {model_name}")
    plt.legend()
    os.makedirs("output", exist_ok=True)
    path = f"output/pr_{model_name.lower()}.png"
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()

    return float(pr_auc)

def _model_disk_size_mb(model) -> float:
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".bin")
    tmp.close()
    joblib.dump(model, tmp.name)
    size_mb = pathlib.Path(tmp.name).stat().st_size / (1024 * 1024)
    os.unlink(tmp.name)
    return float(size_mb)


def _count_mlp_params(mlp: "MLPClassifier") -> int:
    if not hasattr(mlp, "coefs_"):
        return 0
    total = 0
    for W, b in zip(mlp.coefs_, mlp.intercepts_):
        total += W.size + b.size
    return int(total)


def measure_complexity(model, X_test, model_name, repeat_pred=5):
    """Mierzy latencję inferencji oraz rozmiar modelu; dodaje proxy-cechy złożoności."""
    # warm-up
    try:
        if hasattr(model, "predict_proba"):
            _ = model.predict_proba(X_test[:5])
        elif hasattr(model, "decision_function"):
            _ = model.decision_function(X_test[:5])
        else:
            _ = model.predict(X_test[:5])
    except Exception:
        pass

    n = len(X_test)
    t0 = time.perf_counter()
    for _ in range(repeat_pred):
        if hasattr(model, "predict_proba"):
            _ = model.predict_proba(X_test)
        elif hasattr(model, "decision_function"):
            _ = model.decision_function(X_test)
        else:
            _ = model.predict(X_test)
    t1 = time.perf_counter()

    total_pred_s = (t1 - t0) / max(1, repeat_pred)
    per_sample_ms = 1000.0 * total_pred_s / max(1, n)
    size_mb = _model_disk_size_mb(model)

    extras = {}
    clsname = type(model).__name__
    if clsname == "SVC":
        # liczba SV:
        if hasattr(model, "n_support_"):
            extras["n_support_vectors"] = int(sum(model.n_support_))
    if hasattr(model, "n_estimators"):
        extras["n_estimators"] = int(model.n_estimators)
    if hasattr(model, "max_depth") and getattr(model, "max_depth") is not None:
        try:
            extras["max_depth"] = int(model.max_depth)
        except Exception:
            pass
    if HAS_MLP and isinstance(model, MLPClassifier):
        extras["n_params"] = _count_mlp_params(model)

    return {
        "Model": model_name,
        "Predict total (s)": total_pred_s,
        "Predict per sample (ms)": per_sample_ms,
        "Model size (MB)": size_mb,
        **extras,
    }



def train_xgboost(X_train, y_train):
    if not HAS_XGB:
        print("XGBoost not installed — skipping.")
        return None
    xgb = XGBClassifier(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
        eval_metric="logloss", random_state=42, n_jobs=-1
    )
    xgb.fit(X_train, y_train)
    return xgb


def train_mlp(X_train, y_train):
    if not HAS_MLP:
        print("sklearn MLP not available — skipping.")
        return None
    mlp = MLPClassifier(
        hidden_layer_sizes=(128, 64), activation="relu",
        batch_size=32, max_iter=500, random_state=42
    )
    mlp.fit(X_train, y_train)
    return mlp


def train_tabnet(X_train, y_train):
    if not HAS_TABNET:
        print("TabNet not installed — skipping.")
        return None
    tabnet = TabNetClassifier(
        n_d=16, n_a=16, n_steps=3, gamma=1.5,
        n_independent=2, n_shared=2, lambda_sparse=1e-4,
        seed=42, verbose=0
    )
    tabnet.fit(X_train, y_train, max_epochs=200, batch_size=256, virtual_batch_size=128)
    return tabnet


df, X_train, X_test, y_train, y_test, scaler = load_and_prepare_data()
os.makedirs("models", exist_ok=True)
os.makedirs("output", exist_ok=True)
joblib.dump(scaler, "models/scaler.pkl")
print("Scaler saved as models/scaler.pkl")

plot_histograms(df)
plot_correlation_matrix(df)


knn = optimize_knn(X_train, y_train)
svm = optimize_svm(X_train, y_train)
rf = optimize_random_forest(X_train, y_train)

print("\n=== Cross-validation for Random Forest ===")
rf_cv_model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
rf_auc_scores = cross_val_score(rf_cv_model, X_train, y_train, cv=5, scoring='roc_auc')
print(f"AUC (5-fold CV): {rf_auc_scores.mean():.4f} ± {rf_auc_scores.std():.4f}")

save_model(knn, "knn")
save_model(svm, "svm")
save_model(rf, "random_forest")


print("\n=== Ensemble Models Training ===")
catboost = train_catboost(X_train, y_train)
voting = train_voting_classifier(X_train, y_train)
stacking = train_stacking_classifier(X_train, y_train)

save_model(catboost, "catboost")
save_model(voting, "voting")
save_model(stacking, "stacking")

xgb = train_xgboost(X_train, y_train)
mlp = train_mlp(X_train, y_train)
tabnet = train_tabnet(X_train, y_train)


evaluation_results = []
complexity_rows = []

models_for_eval = [
    (knn,      "KNN",          "Blues"),
    (rf,       "RandomForest", "Greens"),
    (svm,      "SVM",          "Reds"),
    (catboost, "CatBoost",     "Purples"),
    (voting,   "Voting",       "Oranges"),
    (stacking, "Stacking",     "Greys"),
]

if xgb is not None:
    models_for_eval.append((xgb, "XGBoost", "Purples"))
if mlp is not None:
    models_for_eval.append((mlp, "MLP", "Greens"))
if tabnet is not None:
    models_for_eval.append((tabnet, "TabNet", "Greys"))

for model, name, cmap in models_for_eval:
    res = evaluate_model(model, X_test, y_test, name)

    plot_confusion_matrix(res["ConfusionMatrix"], name, cmap=cmap)
    plot_roc_auc(model, X_test, y_test, name)
    pr_auc_val = plot_pr_curve(model, X_test, y_test, name)
    roc_auc_val = _compute_roc_auc(model, X_test, y_test)

    res["PR_AUC"] = pr_auc_val
    res["ROC_AUC"] = roc_auc_val
    evaluation_results.append(res)

    complexity_rows.append(measure_complexity(model, X_test, name))

df_results = pd.DataFrame([{k: v for k, v in r.items() if k != "ConfusionMatrix"} for r in evaluation_results])
sort_keys = [k for k in ["ROC_AUC", "PR_AUC", "F1"] if k in df_results.columns]
df_results = df_results.sort_values(sort_keys, ascending=False)
print("\n=== Model Comparison (ROC_AUC / PR_AUC / F1) ===\n")
print(df_results.to_string(index=False))
df_results.to_csv("output/model_comparison.csv", index=False)
print("Model comparison table saved as 'output/model_comparison.csv'")

df_complex = pd.DataFrame(complexity_rows)
print("\n=== Model Complexity ===\n")
print(df_complex.to_string(index=False))
df_complex.to_csv("output/model_complexity.csv", index=False)
print("Model complexity table saved as 'output/model_complexity.csv'")


feature_names = df.drop(columns=["diagnosis"]).columns.tolist()

plot_feature_importance(rf,       feature_names, "RandomForest")
plot_feature_importance(catboost, feature_names, "CatBoost")

print("\n=== SHAP (expanded) for CatBoost ===")
_ = explain_with_shap_expanded(
    model=catboost,
    X_train=X_train,
    X_test=X_test,
    feature_names=feature_names,
    model_name="CatBoost",
    out_dir="output",
    y_test=y_test,                
    max_display_global=20,
    top_k_interactions=5,
    n_top_local=10,
    background_size=200,
    random_state=42,
)


pairs = [
    ("CatBoost", catboost, "Voting",   voting),
    ("CatBoost", catboost, "Stacking", stacking),
    ("Voting",   voting,   "Stacking", stacking),
]
rows = []
for n1, m1, n2, m2 in pairs:
    s1 = get_scores(m1, X_test)
    s2 = get_scores(m2, X_test)
    res = delong_test_with_ci(y_test, s1, s2, alpha=0.95)
    rows.append({
        "Model A": n1,
        "AUC A": res["AUC_1"],
        "AUC A 95% CI": f'[{res["CI_AUC_1_low"]:.3f}, {res["CI_AUC_1_high"]:.3f}]',
        "Model B": n2,
        "AUC B": res["AUC_2"],
        "AUC B 95% CI": f'[{res["CI_AUC_2_low"]:.3f}, {res["CI_AUC_2_high"]:.3f}]',
        "ΔAUC (A-B)": res["Delta"],
        "ΔAUC 95% CI": f'[{res["CI_Delta_low"]:.3f}, {res["CI_Delta_high"]:.3f}]',
        "z": res["z"],
        "p-value": res["p_value"],
    })

df_delong = pd.DataFrame(rows).sort_values("p-value")
m = len(df_delong)
df_delong["p-Holm"] = [min((m - i) * p, 1.0) for i, p in enumerate(df_delong["p-value"].values)]
df_delong["Significance"] = df_delong["p-Holm"].apply(lambda p: "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns")

print("\n=== DeLong test (AUC, ΔAUC 95% CI, Holm) ===\n")
print(df_delong.to_string(index=False))
df_delong.to_csv("output/delong_pairwise_ci.csv", index=False)


cv_models = {
    "CatBoost": train_catboost(X_train, y_train),
    "Voting":   train_voting_classifier(X_train, y_train),
    "Stacking": train_stacking_classifier(X_train, y_train),
}
df_ttest = paired_ttest_cv(cv_models, X_train, y_train, n_splits=5, random_state=42)
df_ttest = df_ttest.sort_values("p-value")
m = len(df_ttest)
df_ttest["p-Holm"] = [min((m - i) * p, 1.0) for i, p in enumerate(df_ttest["p-value"].values)]
df_ttest["Significance"] = df_ttest["p-Holm"].apply(lambda p: "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns")

print("\n=== Paired t-test na AUC z 5-fold CV (z korekcją Holm) ===\n")
print(df_ttest.to_string(index=False))
df_ttest.to_csv("output/paired_ttest_cv.csv", index=False)


print("\n=== Imbalanced strategies benchmark (no leakage) ===")
try:
    from imblearn.pipeline import Pipeline as ImbPipeline
    from imblearn.over_sampling import SMOTE
    from imblearn.combine import SMOTETomek
    from imblearn.under_sampling import RandomUnderSampler
    from sklearn.metrics import (
        make_scorer, balanced_accuracy_score, matthews_corrcoef
    )
    from sklearn.model_selection import StratifiedKFold, cross_validate
    from sklearn.base import clone

    try:
        base_estimator = clone(catboost)
    except Exception:
        base_estimator = RandomForestClassifier(
            n_estimators=100, class_weight="balanced",
            random_state=42, n_jobs=-1
        )

    strategies = {
        "ClassWeightOnly": base_estimator,
        "SMOTE": ImbPipeline([
            ("smote", SMOTE(random_state=42)),
            ("clf", clone(base_estimator)),
        ]),
        "SMOTE_Tomek": ImbPipeline([
            ("smt", SMOTETomek(random_state=42)),
            ("clf", clone(base_estimator)),
        ]),
        "UnderSample": ImbPipeline([
            ("under", RandomUnderSampler(random_state=42)),
            ("clf", clone(base_estimator)),
        ]),
    }


    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",      
        "f1": "f1",
        "bacc": "balanced_accuracy",
        "mcc": "matthews_corrcoef",
    }


    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    rows = []
    for name, est in strategies.items():
        print(f"  CV → {name}")
        res = cross_validate(
            est, X_train, y_train, cv=cv, scoring=scoring,
            n_jobs=-1, return_train_score=False
        )
        rows.append({
            "Strategy": name,
            "ROC-AUC mean": float(np.mean(res["test_roc_auc"])),
            "ROC-AUC std":  float(np.std(res["test_roc_auc"], ddof=1)),
            "PR-AUC mean":  float(np.mean(res["test_pr_auc"])),
            "PR-AUC std":   float(np.std(res["test_pr_auc"], ddof=1)),
            "F1 mean":      float(np.mean(res["test_f1"])),
            "F1 std":       float(np.std(res["test_f1"], ddof=1)),
            "BalancedAcc mean": float(np.mean(res["test_bacc"])),
            "BalancedAcc std":  float(np.std(res["test_bacc"], ddof=1)),
            "MCC mean":     float(np.mean(res["test_mcc"])),
            "MCC std":      float(np.std(res["test_mcc"], ddof=1)),
        })

    df_imb = pd.DataFrame(rows).sort_values(
        ["PR-AUC mean", "F1 mean"], ascending=False
    )
    print("\n=== Imbalanced strategies (5-fold CV): mean ± std ===")
    with pd.option_context("display.float_format", lambda x: f"{x:.4f}"):
        print(df_imb.to_string(index=False))

    out_path = "output/imbalance_benchmark.csv"
    df_imb.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")

except ImportError:
    print("imblearn not found. To enable SMOTE/SMOTE+Tomek/Under-sampling, install: pip install imbalanced-learn")
