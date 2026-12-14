"""Train & compare models, save the best one.
Dataset: data/urls.csv with columns  url,label  (1 = phishing/fake, 0 = legit)."""
import json
import os
import sys

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from features import extract_features, FEATURE_NAMES  # noqa: E402

try:
    from xgboost import XGBClassifier
except ImportError:
    XGBClassifier = None


def load(path="data/urls.csv"):
    df = pd.read_csv(path).dropna(subset=["url", "label"])
    if df["label"].dtype == object:  # Kaggle-style text labels
        df["label"] = df["label"].str.lower().map(lambda x: 0 if x in ("benign", "legitimate", "good", "legit") else 1)
    X = pd.DataFrame([extract_features(u) for u in df["url"]])[FEATURE_NAMES]
    return X, df["label"].astype(int)


def main():
    X, y = load()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    models = {
        "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
        "GradientBoosting": GradientBoostingClassifier(random_state=42),
    }
    if XGBClassifier:
        models["XGBoost"] = XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1, eval_metric="logloss")

    results, best_name, best_f1 = {}, None, -1
    for name, m in models.items():
        m.fit(Xtr, ytr)
        pred = m.predict(Xte)
        r = {"accuracy": accuracy_score(yte, pred), "precision": precision_score(yte, pred),
             "recall": recall_score(yte, pred), "f1": f1_score(yte, pred),
             "confusion_matrix": confusion_matrix(yte, pred).tolist()}
        results[name] = r
        print(f"{name:20s} acc={r['accuracy']:.3f} prec={r['precision']:.3f} rec={r['recall']:.3f} f1={r['f1']:.3f}")
        if r["f1"] > best_f1:
            best_name, best_f1 = name, r["f1"]

    print(f"\nBest model: {best_name}")
    os.makedirs("models", exist_ok=True)
    joblib.dump(models[best_name], "models/best_model.joblib")
    json.dump({"best": best_name, "results": results}, open("models/metrics.json", "w"), indent=2)


if __name__ == "__main__":
    main()
