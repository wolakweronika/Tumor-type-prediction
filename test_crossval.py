from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.metrics import roc_auc_score, f1_score, average_precision_score, balanced_accuracy_score
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import StandardScaler
from sklearn.base import clone
from sklearn.utils.validation import check_is_fitted

from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

from imblearn.pipeline import Pipeline 
from imblearn.over_sampling import SMOTE, ADASYN

import numpy as np
import pandas as pd

from src.data_preparation import load_and_prepare_data

df, X_train, X_test, y_train, y_test, scaler = load_and_prepare_data()

cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
scoring = {
    "roc_auc": "roc_auc",
    "f1": "f1",
    "ap": "average_precision",
    "bacc": "balanced_accuracy",
}

base_models = {
    "LogReg": SkPipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
    ]),
    "SVM (RBF)": SkPipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(kernel="rbf", probability=True, class_weight="balanced", random_state=42))
    ]),
    "SGD (log_loss)": SkPipeline([
        ("scaler", StandardScaler()),
        ("clf", SGDClassifier(loss="log_loss", max_iter=1000, class_weight="balanced", random_state=42))
    ]),
    "RandomForest": SkPipeline([
        ("clf", RandomForestClassifier(n_estimators=100, class_weight="balanced", random_state=42, n_jobs=-1))
    ]),
    "kNN": SkPipeline([
        ("scaler", StandardScaler()),
        ("clf", KNeighborsClassifier(n_neighbors=5))
    ]),
}

samplers = {
    "None": None,
    "SMOTE": SMOTE(random_state=42),
    "ADASYN": ADASYN(random_state=42),
}

results = []

for model_name, model_pipe in base_models.items():
    for sampler_name, sampler in samplers.items():
        if sampler is None:
            pipe = clone(model_pipe)
        else:
        
            pipe = Pipeline([("sampler", sampler)] + list(clone(model_pipe).steps))
            try:
                pipe.set_params(clf__class_weight=None)
            except Exception:
                pass  

        cv_scores = cross_validate(
            pipe, X_train, y_train,
            cv=cv, scoring=scoring, n_jobs=-1, return_train_score=False
        )

        results.append({
            "model": model_name,
            "balancing": sampler_name,
            **{f"{m}_mean": np.mean(cv_scores[f"test_{m}"]) for m in scoring},
            **{f"{m}_std":  np.std(cv_scores[f"test_{m}"])  for m in scoring},
        })

summary = pd.DataFrame(results).sort_values("roc_auc_mean", ascending=False)
with pd.option_context("display.max_rows", None, "display.max_columns", None, "display.width", 120):
    print("\n=== 10-fold stratified CV (means ± std) ===")
    print(summary[["model","balancing",
                   "roc_auc_mean","roc_auc_std",
                   "ap_mean","ap_std",
                   "f1_mean","f1_std",
                   "bacc_mean","bacc_std"]])

best_row = summary.iloc[0]
best_model_name = best_row["model"]
best_balancing = best_row["balancing"]

print(f"\nBest CV model: {best_model_name} with {best_balancing}")

base = clone(base_models[best_model_name])
if best_balancing == "None":
    best_pipe = base
else:
    best_pipe = Pipeline([("sampler", samplers[best_balancing])] + list(base.steps))
    try:
        best_pipe.set_params(clf__class_weight=None)
    except Exception:
        pass

best_pipe.fit(X_train, y_train)

if hasattr(best_pipe, "predict_proba"):
    y_proba = best_pipe.predict_proba(X_test)[:, 1]
elif hasattr(best_pipe, "decision_function"):
    y_proba = best_pipe.decision_function(X_test)
else:
    y_proba = None

y_pred = best_pipe.predict(X_test)

metrics_test = {
    "ROC AUC": roc_auc_score(y_test, y_proba) if y_proba is not None else np.nan,
    "Average Precision": average_precision_score(y_test, y_proba) if y_proba is not None else np.nan,
    "F1": f1_score(y_test, y_pred),
    "Balanced Accuracy": balanced_accuracy_score(y_test, y_pred),
}

print("\n Test set performance (single final fit, unbiased)")
for k, v in metrics_test.items():
    print(f"{k}: {v:.4f}")
