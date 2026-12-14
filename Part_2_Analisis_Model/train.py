import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_recall_curve, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from booking import CATEGORIES, DATA_PATH, FEATURES, MODEL_PATH, NUMERIC_FIELDS, RESULTS_PATH, TARGET

SEED = 42
RECALL_TARGET = 0.80


def make_pipeline(estimator):
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])
    numerical = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    preprocessing = ColumnTransformer([
        ("category", categorical, list(CATEGORIES)),
        ("number", numerical, list(NUMERIC_FIELDS)),
    ])
    return Pipeline([("preprocessing", preprocessing), ("classifier", estimator)])


def evaluate(estimator, features, target, threshold=None):
    positive_column = list(estimator.classes_).index(1)
    probability = estimator.predict_proba(features)[:, positive_column]
    predicted = estimator.predict(features) if threshold is None else (probability >= threshold)
    return {
        "accuracy": accuracy_score(target, predicted),
        "precision": precision_score(target, predicted, zero_division=0),
        "recall": recall_score(target, predicted, zero_division=0),
        "f1": f1_score(target, predicted, zero_division=0),
        "roc_auc": roc_auc_score(target, probability),
        "confusion_matrix": confusion_matrix(target, predicted, labels=[0, 1]).tolist(),
    }


def select_threshold(estimator, features, target, cv, groups, jobs):
    probabilities = cross_val_predict(
        estimator, features, target, cv=cv.split(features, target, groups),
        method="predict_proba", n_jobs=jobs,
    )[:, list(estimator.classes_).index(1)]
    precision, recall, thresholds = precision_recall_curve(target, probabilities)
    eligible = np.flatnonzero(recall[:-1] > RECALL_TARGET)
    p, r = precision[eligible], recall[eligible]
    best = eligible[np.argmax(2 * p * r / (p + r))]
    return float(thresholds[best]), float(recall[best]), float(precision[best])


def train(data_path, model_path, results_path, jobs):
    raw = pd.read_csv(data_path)
    data = raw.loc[raw[TARGET].isin([0, 1])].copy()
    # Pertahankan baris historis. Booking dengan fitur identik berbagi fold.
    features = data[FEATURES]
    target = data[TARGET].astype(int)
    groups = pd.util.hash_pandas_object(features, index=False)
    split = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, test_idx = next(split.split(features, target, groups))
    x_train, x_test = features.iloc[train_idx], features.iloc[test_idx]
    y_train, y_test = target.iloc[train_idx], target.iloc[test_idx]
    cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
    cv_groups = groups.iloc[train_idx]
    assert set(cv_groups).isdisjoint(groups.iloc[test_idx])

    candidates = {
        "Logistic Regression": (
            LogisticRegression(max_iter=500, random_state=SEED),
            {"classifier__C": [0.1, 1, 10], "classifier__class_weight": [None, "balanced"]},
        ),
        "Decision Tree": (
            DecisionTreeClassifier(random_state=SEED),
            {"classifier__max_depth": [5, 10, 16], "classifier__min_samples_leaf": [10, 40]},
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=60, random_state=SEED),
            {"classifier__max_depth": [10, 18, None], "classifier__min_samples_leaf": [3, 15]},
        ),
    }
    baseline = DummyClassifier(strategy="most_frequent").fit(x_train, y_train)
    report = {
        "scikit_learn": sklearn.__version__,
        "rows_raw": len(raw),
        "columns_raw": len(raw.columns),
        "raw_duplicate_rows": int(raw.duplicated().sum()),
        "missing": features.isna().sum().to_dict(),
        "features": FEATURES,
        "seed": SEED,
        "train_rows": len(x_train),
        "test_rows": len(x_test),
        "train_canceled": int(y_train.sum()),
        "test_canceled": int(y_test.sum()),
        "baseline": evaluate(baseline, x_test, y_test),
        "models": {},
    }
    fitted = {}
    for name, (estimator, parameters) in candidates.items():
        search = GridSearchCV(
            make_pipeline(estimator), parameters, scoring="f1", cv=cv,
            return_train_score=True, n_jobs=jobs, error_score="raise",
        )
        print(f"Tuning {name} (3 fold x 6 kombinasi)...", flush=True)
        search.fit(x_train, y_train, groups=cv_groups)
        fitted[name] = search.best_estimator_
        best = search.best_index_
        report["models"][name] = {
            "parameters": search.best_params_,
            "cv_train_f1": search.cv_results_["mean_train_score"][best],
            "cv_validation_f1": search.best_score_,
            "cv_validation_f1_std": search.cv_results_["std_test_score"][best],
        }

    winner = max(fitted, key=lambda name: report["models"][name]["cv_validation_f1"])
    report["selected_model"] = winner
    threshold, validation_recall, validation_precision = select_threshold(
        fitted[winner], x_train, y_train, cv, cv_groups, jobs,
    )
    for name, estimator in fitted.items():
        report["models"][name]["test"] = evaluate(estimator, x_test, y_test)
    report["deployment"] = {
        "threshold": threshold,
        "recall_target": RECALL_TARGET,
        "validation_recall": validation_recall,
        "validation_precision": validation_precision,
        "test": evaluate(fitted[winner], x_test, y_test, threshold),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    artifact = {
        "format": 1,
        "scikit_learn": sklearn.__version__,
        "name": winner,
        "threshold": threshold,
        "pipeline": fitted[winner],
    }
    with NamedTemporaryFile(dir=model_path.parent, suffix=".joblib", delete=False) as tmp:
        pending_model = Path(tmp.name)
    try:
        joblib.dump(artifact, pending_model, compress=3)
        pending_model.replace(model_path)
    finally:
        pending_model.unlink(missing_ok=True)
    results_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Model terpilih: {winner}\nModel: {model_path}\nEvaluasi: {results_path}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Latih dan evaluasi model pembatalan booking hotel.")
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--results", type=Path, default=RESULTS_PATH)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    train(args.data, args.model, args.results, args.jobs)
