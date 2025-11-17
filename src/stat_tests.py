import numpy as np
from sklearn.metrics import roc_auc_score
from scipy.stats import norm, ttest_rel
from sklearn.model_selection import StratifiedKFold, cross_val_score
import pandas as pd

def get_scores(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    elif hasattr(model, "decision_function"):
        return model.decision_function(X)
    else:
        raise AttributeError(f"{type(model).__name__} nie udostępnia predict_proba ani decision_function.")

def _compute_midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N, dtype=float)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5*(i + j - 1) + 1
        i = j
    T2 = np.empty(N, dtype=float)
    T2[J] = T
    return T2

def _fast_delong(preds, y_true):
    assert set(np.unique(y_true)).issubset({0,1})
    order = np.argsort(-y_true) 
    y = y_true[order]
    preds = preds[:, order]

    n_pos = np.sum(y == 1)
    n_neg = np.sum(y == 0)
    pos_scores = preds[:, :n_pos]
    neg_scores = preds[:, n_pos:]

    tx = np.array([_compute_midrank(ps) for ps in pos_scores])
    ty = np.array([_compute_midrank(ns) for ns in neg_scores])
    tz = np.array([_compute_midrank(np.concatenate([ps, ns])) for ps, ns in zip(pos_scores, neg_scores)])

    aucs = (tz[:, :n_pos].sum(axis=1) - tx.sum(axis=1) * (n_pos+1)/2.0) / (n_pos * n_neg)

    v01 = (tz[:, :n_pos] - tx) / n_neg
    v10 = 1.0 - (tz[:, n_pos:] - ty) / n_pos

    S = np.cov(v01, rowvar=True) / n_pos + np.cov(v10, rowvar=True) / n_neg
    return aucs, S

def delong_test(y_true, scores1, scores2):
    import numpy as np
    y_true = np.asarray(y_true).astype(int)
    preds = np.vstack([scores1, scores2])

    order = np.argsort(-y_true)
    y = y_true[order]
    preds = preds[:, order]

    n_pos = np.sum(y == 1)
    n_neg = np.sum(y == 0)
    pos_scores = preds[:, :n_pos]
    neg_scores = preds[:, n_pos:]

    def _compute_midrank(x):
        J = np.argsort(x)
        Z = x[J]
        N = len(x)
        T = np.zeros(N, dtype=float)
        i = 0
        while i < N:
            j = i
            while j < N and Z[j] == Z[i]:
                j += 1
            T[i:j] = 0.5 * (i + j - 1) + 1
            i = j
        T2 = np.empty(N, dtype=float)
        T2[J] = T
        return T2

    tx = np.array([_compute_midrank(ps) for ps in pos_scores])
    ty = np.array([_compute_midrank(ns) for ns in neg_scores])
    tz = np.array([_compute_midrank(np.concatenate([ps, ns])) for ps, ns in zip(pos_scores, neg_scores)])

    aucs = (tz[:, :n_pos].sum(axis=1) / n_pos - (n_pos + 1) / 2.0) / n_neg

    v01 = (tz[:, :n_pos] - tx) / n_neg
    v10 = 1.0 - (tz[:, n_pos:] - ty) / n_pos
    S = np.cov(v01, rowvar=True) / n_pos + np.cov(v10, rowvar=True) / n_neg

    auc1, auc2 = aucs
    var = S[0, 0] + S[1, 1] - 2 * S[0, 1]
    z = (auc1 - auc2) / np.sqrt(var)
    from scipy.stats import norm
    p = 2 * norm.sf(abs(z))
    return {"AUC_1": auc1, "AUC_2": auc2, "Delta": auc1 - auc2, "z": z, "p_value": p}


def paired_ttest_cv(models: dict, X, y, n_splits=5, random_state=42):
    """
    models: dict {nazwa: estimator}
    Zwraca: listę porównań parami z t-testem sparowanym na wynikach CV (AUC).
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scores = {}
    for name, est in models.items():
        scores[name] = cross_val_score(est, X, y, cv=cv, scoring='roc_auc')
    names = list(scores.keys())
    rows = []
    for i in range(len(names)):
        for j in range(i+1, len(names)):
            a, b = names[i], names[j]
            t_stat, p = ttest_rel(scores[a], scores[b])
            rows.append({
                "Model A": a,
                "Model B": b,
                "AUC A (mean±sd)": f"{scores[a].mean():.4f}±{scores[a].std():.4f}",
                "AUC B (mean±sd)": f"{scores[b].mean():.4f}±{scores[b].std():.4f}",
                "t": t_stat,
                "p-value": p
            })
    return pd.DataFrame(rows)

def delong_test_with_ci(y_true, scores1, scores2, alpha=0.95):
    preds = np.vstack([scores1, scores2])

    order = np.argsort(-y_true)
    y = np.asarray(y_true)[order].astype(int)
    preds = preds[:, order]

    n_pos = np.sum(y == 1)
    n_neg = np.sum(y == 0)
    pos_scores = preds[:, :n_pos]
    neg_scores = preds[:, n_pos:]

    def _compute_midrank(x):
        J = np.argsort(x); Z = x[J]; N = len(x); T = np.zeros(N, float); i = 0
        while i < N:
            j = i
            while j < N and Z[j] == Z[i]: j += 1
            T[i:j] = 0.5*(i+j-1)+1
            i = j
        T2 = np.empty(N, float); T2[J] = T; return T2

    tx = np.array([_compute_midrank(ps) for ps in pos_scores])
    ty = np.array([_compute_midrank(ns) for ns in neg_scores])
    tz = np.array([_compute_midrank(np.concatenate([ps, ns])) for ps, ns in zip(pos_scores, neg_scores)])

    aucs = (tz[:, :n_pos].sum(axis=1)/n_pos - (n_pos+1)/2.0) / n_neg

    v01 = (tz[:, :n_pos] - tx) / n_neg
    v10 = 1.0 - (tz[:, n_pos:] - ty) / n_pos
    S = np.cov(v01, rowvar=True)/n_pos + np.cov(v10, rowvar=True)/n_neg

    auc1, auc2 = aucs
    var1, var2 = S[0,0], S[1,1]
    var_delta = var1 + var2 - 2*S[0,1]

    zcrit = norm.ppf(0.5 + alpha/2.0)
    ci_auc1 = (auc1 - zcrit*np.sqrt(var1), auc1 + zcrit*np.sqrt(var1))
    ci_auc2 = (auc2 - zcrit*np.sqrt(var2), auc2 + zcrit*np.sqrt(var2))
    delta = auc1 - auc2
    ci_delta = (delta - zcrit*np.sqrt(var_delta), delta + zcrit*np.sqrt(var_delta))

    z = delta / np.sqrt(var_delta)
    p = 2*norm.sf(abs(z))

    return {
        "AUC_1": auc1, "CI_AUC_1_low": ci_auc1[0], "CI_AUC_1_high": ci_auc1[1],
        "AUC_2": auc2, "CI_AUC_2_low": ci_auc2[0], "CI_AUC_2_high": ci_auc2[1],
        "Delta": delta, "CI_Delta_low": ci_delta[0], "CI_Delta_high": ci_delta[1],
        "z": z, "p_value": p
    }