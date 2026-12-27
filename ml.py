"""Customer lifetime value, employee attrition and fraud detection.

Plain functions with no Streamlit code, so they can be tested on their own.
"""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
YES = {"yes", "y", "true", "1", "1.0", "left", "fraud"}
NO = {"no", "n", "false", "0", "0.0", "stayed", "legit"}


def estimate_clv(cust, margin=0.2):
    """Formula estimate: spend x margin / churn, where churn = 1 - repeat rate.

    Churn is floored at 20% (at most 5x spend x margin), because the formula
    explodes when nearly every customer bought again. Not a prediction.
    """
    if not 0 < margin <= 1:
        raise ValueError("Margin must be between 0 and 100%.")
    churn = max(1 - float((cust["frequency"] >= 2).mean()), 0.2)
    return cust["monetary"] * margin / churn


def binary_target(series):
    """Turn a Yes/No or 0/1 column into 1/0."""
    text = series.astype(str).str.strip().str.lower()
    if series.isna().any() or not set(text.unique()) <= YES | NO:
        raise ValueError("The target column must hold only Yes/No or 1/0, "
                         "with no blanks.")
    y = text.isin(YES).astype(int)
    if y.nunique() < 2:
        raise ValueError("The target column has only one outcome.")
    if min(y.sum(), len(y) - y.sum()) < 10:
        raise ValueError("At least 10 rows of each outcome are needed.")
    return y


def feature_table(df, target):
    """Numeric and low-cardinality text columns, one-hot encoded.

    Returns (X, source) where source maps each encoded column to its original.
    """
    parts, source = [], {}
    for col in df.columns:
        if col == target:
            continue
        s = df[col]
        if s.nunique(dropna=True) <= 1:
            continue
        name = str(col).lower().replace("_", "").replace(" ", "")
        if name in ("id", "employeenumber", "employeeid", "transactionid", "unnamed:0"):
            continue
        if pd.api.types.is_numeric_dtype(s):
            part = s.fillna(s.median()).astype(float).to_frame(str(col))
        elif s.nunique() <= 30:
            part = pd.get_dummies(s.fillna("missing").astype(str),
                                  prefix=str(col), dtype=float)
        else:
            continue
        parts.append(part)
        source.update({c: str(col) for c in part.columns})
    if not parts:
        raise ValueError("No usable feature columns were found.")
    return pd.concat(parts, axis=1), source


def evaluate(y_true, prob, threshold=0.5):
    """Confusion matrix and scores at one decision threshold."""
    y = np.asarray(y_true)
    pred = (np.asarray(prob) >= threshold).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "accuracy": (tp + tn) / len(y),
            "baseline": float(max(y.mean(), 1 - y.mean())),
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "precision": tp / (tp + fp) if tp + fp else 0.0}


def _ranking_scores(y, prob):
    fpr, tpr, _ = roc_curve(y, prob)
    return {"auc": float(roc_auc_score(y, prob)),
            "pr_auc": float(average_precision_score(y, prob)),
            "fpr": fpr, "tpr": tpr}


def train_attrition(df, target, trees=200):
    """Random Forest with balanced class weights, tested on a held-out 25%."""
    y = binary_target(df[target])
    X, source = feature_table(df, target)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=SEED)
    model = RandomForestClassifier(
        n_estimators=trees, min_samples_leaf=5, class_weight="balanced",
        random_state=SEED, n_jobs=1).fit(X_train, y_train)
    prob = model.predict_proba(X_test)[:, 1]
    importance = (pd.Series(model.feature_importances_, index=X.columns)
                    .groupby(source).sum().sort_values(ascending=False))
    return {"y": y_test.to_numpy(), "prob": prob, "index": X_test.index,
            "importance": importance, "train_rows": len(X_train),
            **_ranking_scores(y_test, prob)}


def train_fraud(df, target):
    """Logistic Regression, with and without SMOTE, on a held-out 20%.

    Scaling and SMOTE are fitted on the training rows only, so the test rows
    keep the real fraud rate.
    """
    y = binary_target(df[target])
    X = df.drop(columns=[target]).select_dtypes("number")
    X = X[[c for c in X.columns
           if X[c].nunique() > 1 and str(c).lower() not in ("id", "transaction_id", "unnamed: 0")]]
    if X.empty:
        raise ValueError("Fraud detection needs numeric feature columns.")
    X = X.fillna(X.median())
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)
    scaler = StandardScaler().fit(X_train)
    A, B = scaler.transform(X_train), scaler.transform(X_test)
    neighbours = min(5, int(y_train.sum()) - 1)
    A_res, y_res = SMOTE(random_state=SEED, k_neighbors=neighbours).fit_resample(A, y_train)

    def fit(features, labels):
        model = LogisticRegression(max_iter=1000).fit(features, labels)
        prob = model.predict_proba(B)[:, 1]
        return {"prob": prob, **_ranking_scores(y_test, prob)}

    return {"y": y_test.to_numpy(), "smote": fit(A_res, y_res), "plain": fit(A, y_train),
            "before": (int((y_train == 0).sum()), int(y_train.sum())),
            "after": (int((y_res == 0).sum()), int((y_res == 1).sum()))}
