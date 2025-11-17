import os
import shap
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from typing import Optional

plt.rcParams["figure.dpi"] = 120


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _to_frame(X, feature_names):
    if isinstance(X, pd.DataFrame):
        return X
    return pd.DataFrame(X, columns=feature_names)


def _pick_background(X: pd.DataFrame, max_background: int = 200, random_state: int = 42) -> pd.DataFrame:
    if len(X) <= max_background:
        return X.copy()
    return X.sample(n=max_background, random_state=random_state)


def _choose_explainer(model, X_bg: pd.DataFrame):
  
    name = type(model).__name__.lower()
    try:
        if any(k in name for k in ["forest", "xgb", "catboost", "gbm", "lightgbm", "gradientboost", "extratrees", "tree"]):
            return shap.TreeExplainer(model, data=X_bg, feature_perturbation="interventional", model_output="probability")
        if "logisticregression" in name:
            return shap.LinearExplainer(model, X_bg, feature_dependence="independent")

        return shap.KernelExplainer(model.predict_proba, X_bg, link="logit")
    except Exception:

        return shap.KernelExplainer(model.predict_proba, X_bg, link="logit")


def _get_proba(model, X: pd.DataFrame) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        s = model.decision_function(X)
        return 1 / (1 + np.exp(-s))  
    raise AttributeError("Model nie ma predict_proba ani decision_function.")


def _mean_abs_shap(shap_vals: np.ndarray) -> np.ndarray:
    """Średnia bezwzględna wartość SHAP na cechę."""
    if isinstance(shap_vals, list) and len(shap_vals) == 2:
        sv = shap_vals[1]  
    else:
        sv = shap_vals
    return np.abs(sv).mean(axis=0)



def plot_feature_importance(model, feature_names, model_name):
    if not hasattr(model, "feature_importances_"):
        print(f"{model_name} does not support feature_importances_.")
        return
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]

    _ensure_dir("output")
    plt.figure(figsize=(12, 8))

    normed = importances[indices] / max(importances) if max(importances) > 0 else importances[indices]

    plt.bar(
        range(len(importances)),
        importances[indices],
        align="center",
        color=plt.cm.viridis(normed)
    )
    plt.title(f"{model_name} – Feature Importance", fontsize=16)
    plt.xticks(
        range(len(importances)),
        [feature_names[i] for i in indices],
        rotation=60,
        ha='right',
        fontsize=10
    )
    plt.ylabel("Importance", fontsize=12)
    plt.tight_layout()
    path = f"output/feature_importance_{model_name.lower()}.png"
    plt.savefig(path, dpi=400, bbox_inches="tight")
    plt.close()
    print(f" Feature importance saved: {path}")


def plot_global_shap(
    shap_values,
    X: pd.DataFrame,
    model_name: str,
    out_dir: str = "output",
    max_display: int = 20
):
    _ensure_dir(out_dir)

    try:
        plt.figure(figsize=(10, 0.35 * max_display + 2))
        shap.summary_plot(shap_values, X, max_display=max_display, show=False)
        path = os.path.join(out_dir, f"shap_summary_beeswarm_{model_name.lower()}.png")
        plt.savefig(path, bbox_inches="tight")
        plt.close()
        print(f" SHAP summary (beeswarm) saved: {path}")
    except Exception as e:
        plt.close()
        print(f" SHAP beeswarm error: {e}")

    try:
        plt.figure(figsize=(10, 0.35 * max_display + 2))
        shap.summary_plot(shap_values, X, plot_type="bar", max_display=max_display, show=False)
        path = os.path.join(out_dir, f"shap_summary_bar_{model_name.lower()}.png")
        plt.savefig(path, bbox_inches="tight")
        plt.close()
        print(f" SHAP summary (bar) saved: {path}")
    except Exception as e:
        plt.close()
        print(f" SHAP bar error: {e}")


def plot_interactions(
    explainer,
    shap_values,
    model,
    X: pd.DataFrame,
    model_name: str,
    out_dir: str = "output",
    top_k: int = 5
):
    _ensure_dir(out_dir)

    inter = None
    try:
        inter = explainer.shap_interaction_values(X)
    except Exception as e:
        inter = None
        print(f" SHAP interaction values not available for {model_name}: {e}")

    if inter is not None:
        try:
            mean_abs = np.mean(np.abs(inter), axis=0)  
            order = np.argsort(-np.diag(mean_abs))
            ordered = mean_abs[order][:, order]
            plt.figure(figsize=(8, 7))
            plt.imshow(ordered, aspect="auto")
            plt.colorbar(label="mean |interaction SHAP|")
            feat_names = np.array(X.columns)[order]
            plt.xticks(range(len(feat_names)), feat_names, rotation=90)
            plt.yticks(range(len(feat_names)), feat_names)
            plt.title(f"SHAP interaction heatmap — {model_name}")
            path = os.path.join(out_dir, f"shap_interactions_heatmap_{model_name.lower()}.png")
            plt.tight_layout()
            plt.savefig(path, bbox_inches="tight")
            plt.close()
            print(f" SHAP interaction heatmap saved: {path}")
        except Exception as e:
            plt.close()
            print(f" SHAP interaction heatmap error: {e}")

    try:
        mav = _mean_abs_shap(shap_values)
        top_idx = np.argsort(-mav)[:top_k]
        for idx in top_idx:
            feat = X.columns[idx]
            plt.figure(figsize=(7, 5))
            shap.dependence_plot(feat, shap_values, X, interaction_index="auto", show=False)
            path = os.path.join(out_dir, f"shap_dependence_{model_name.lower()}_{feat}.png")
            plt.tight_layout()
            plt.savefig(path, bbox_inches="tight")
            plt.close()
            print(f" SHAP dependence saved: {path}")
    except Exception as e:
        plt.close()
        print(f" SHAP dependence error: {e}")



def plot_local_explanations(
    explainer,
    shap_values,
    X: pd.DataFrame,
    model,
    model_name: str,
    out_dir: str = "output",
    y_true: Optional[np.ndarray] = None,
    n_top_features: int = 10
):

    _ensure_dir(out_dir)
    proba = _get_proba(model, X)
    pred = (proba >= 0.5).astype(int)
    confidence = np.abs(proba - 0.5)

    candidates = {}

    pos_idx = np.where(pred == 1)[0]
    if len(pos_idx) > 0:
        i = pos_idx[np.argmax(proba[pos_idx])]
        candidates["high_conf_pos"] = i

    neg_idx = np.where(pred == 0)[0]
    if len(neg_idx) > 0:
        i = neg_idx[np.argmax(1 - proba[neg_idx])]
        candidates["high_conf_neg"] = i

    i_unc = int(np.argmin(confidence))
    candidates["uncertain"] = i_unc

    if y_true is not None:
        wrong = np.where(pred != y_true)[0]
        if len(wrong) > 0:
            i = wrong[np.argmax(confidence[wrong])]
            candidates["confident_error"] = i

    if isinstance(shap_values, list) and len(shap_values) == 2:
        sv = shap_values[1]
        expected_value = getattr(explainer, "expected_value", [None, None])[1]
    else:
        sv = shap_values
        expected_value = getattr(explainer, "expected_value", None)

    rows = []
    for tag, i in candidates.items():
        try:
            x_row = X.iloc[i:i+1]
            shap_row = sv[i]

            exp = shap.Explanation(
                values=shap_row,
                base_values=expected_value,
                data=x_row.values[0],
                feature_names=X.columns.tolist()
            )
            plt.figure(figsize=(9, 6))
            shap.plots.waterfall(exp, max_display=n_top_features, show=False)
            path_wf = os.path.join(out_dir, f"shap_waterfall_{model_name.lower()}_{tag}.png")
            plt.tight_layout()
            plt.savefig(path_wf, bbox_inches="tight")
            plt.close()
            print(f" Waterfall saved: {path_wf}")

            try:
                plt.figure(figsize=(9, 5))
                shap.decision_plot(expected_value, sv[i], X.columns, show=False)
                path_dec = os.path.join(out_dir, f"shap_decision_{model_name.lower()}_{tag}.png")
                plt.tight_layout()
                plt.savefig(path_dec, bbox_inches="tight")
                plt.close()
                print(f" Decision plot saved: {path_dec}")
            except Exception as e:
                plt.close()
                print(f" Decision plot error for {tag}: {e}")

            abs_vals = np.abs(shap_row)
            order = np.argsort(-abs_vals)[:n_top_features]
            for rank, j in enumerate(order, start=1):
                rows.append({
                    "case": tag,
                    "index": i,
                    "predicted_proba": float(proba[i]),
                    "predicted_label": int(pred[i]),
                    "true_label": (int(y_true[i]) if y_true is not None else None),
                    "feature": X.columns[j],
                    "feature_value": float(x_row.iloc[0, j]),
                    "shap_value": float(shap_row[j]),
                    "abs_shap": float(abs_vals[j]),
                    "rank": rank
                })
        except Exception as e:
            print(f" Local explanation error for {tag}: {e}")

    if rows:
        df = pd.DataFrame(rows)
        path_csv = os.path.join(out_dir, f"shap_case_studies_{model_name.lower()}.csv")
        df.to_csv(path_csv, index=False)
        print(f" Case-study table saved: {path_csv}")



def explain_with_shap_expanded(
    model,
    X_train,
    X_test,
    feature_names,
    model_name: str,
    out_dir: str = "output",
    y_test: Optional[np.ndarray] = None,
    max_display_global: int = 20,
    top_k_interactions: int = 5,
    n_top_local: int = 10,
    background_size: int = 200,
    random_state: int = 42,
):

    _ensure_dir(out_dir)

    if len(set(feature_names)) != len(feature_names):
        raise ValueError("Feature names must be unique for SHAP to work correctly.")

    X_tr = _to_frame(X_train, feature_names)
    X_te = _to_frame(X_test, feature_names)

    X_bg = _pick_background(X_tr, max_background=background_size, random_state=random_state)
    explainer = _choose_explainer(model, X_bg)

    try:
        shap_values = explainer.shap_values(X_te)
    except Exception:
        X_small = _pick_background(X_te, max_background=min(200, len(X_te)))
        shap_values = explainer.shap_values(X_small)
        print(" Warning: SHAP computed on a subsample of X_test to keep runtime reasonable.")

    plot_global_shap(shap_values, X_te, model_name, out_dir, max_display=max_display_global)

    plot_interactions(explainer, shap_values, model, X_te, model_name, out_dir, top_k=top_k_interactions)

    plot_local_explanations(explainer, shap_values, X_te, model, model_name, out_dir, y_true=y_test, n_top_features=n_top_local)

    return {
        "beeswarm": os.path.join(out_dir, f"shap_summary_beeswarm_{model_name.lower()}.png"),
        "bar": os.path.join(out_dir, f"shap_summary_bar_{model_name.lower()}.png"),
        "case_studies_csv": os.path.join(out_dir, f"shap_case_studies_{model_name.lower()}.csv"),
    }
