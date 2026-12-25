"""Compare three churn models, keep the best one and save its test results."""
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

SEED = 42


def load_data(path="data/telco.csv"):
    df = pd.read_csv(path)
    # New customers have a blank TotalCharges
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    X = df.drop(columns=["customerID", "Churn"])
    y = (df["Churn"] == "Yes").astype(int)
    return X, y


def build_pipeline(model, X):
    numeric = X.select_dtypes("number").columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]
    prep = ColumnTransformer([
        ("num", Pipeline([("fill", SimpleImputer(strategy="median")),
                          ("scale", StandardScaler())]), numeric),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ])
    # SMOTE runs only while fitting, so validation data is never resampled
    return Pipeline([("prep", prep), ("smote", SMOTE(random_state=SEED)), ("model", model)])


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, random_state=SEED),
        "XGBoost": XGBClassifier(
            n_estimators=200, max_depth=3, learning_rate=0.05,
            eval_metric="logloss", random_state=SEED),
    }
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv = {name: cross_val_score(build_pipeline(m, X), X_train, y_train,
                                cv=folds, scoring="roc_auc").mean()
          for name, m in models.items()}
    best = max(cv, key=cv.get)

    pipe = build_pipeline(models[best], X).fit(X_train, y_train)
    prob = pipe.predict_proba(X_test)[:, 1]
    pred = (prob >= 0.5).astype(int)
    results = {
        "model": best,
        "cv_roc_auc": {k: round(float(v), 3) for k, v in cv.items()},
        "test": {
            "precision": round(float(precision_score(y_test, pred)), 3),
            "recall": round(float(recall_score(y_test, pred)), 3),
            "f1": round(float(f1_score(y_test, pred)), 3),
            "roc_auc": round(float(roc_auc_score(y_test, prob)), 3),
        },
    }

    imp = permutation_importance(pipe, X_test, y_test, scoring="roc_auc",
                                 n_repeats=10, random_state=SEED)
    top = pd.Series(imp.importances_mean, index=X.columns).nlargest(8)[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(top.index, top.values, color="#1f4e5f")
    ax.set_xlabel("Drop in ROC-AUC when the column is shuffled")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("reports/importance.png", dpi=150)

    joblib.dump(pipe, "models/churn.joblib")
    with open("reports/metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
