from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

try:
    from .data import (
        CATEGORICAL_FEATURES,
        MODEL_FEATURES,
        NUMERIC_FEATURES,
        RAW_FEATURES,
        SessionFeatureEngineer,
        get_feature_frame,
        load_dataset,
    )
except ImportError:  # pragma: no cover - supports `python src/train.py`
    from data import (
        CATEGORICAL_FEATURES,
        MODEL_FEATURES,
        NUMERIC_FEATURES,
        RAW_FEATURES,
        SessionFeatureEngineer,
        get_feature_frame,
        load_dataset,
    )


def make_logistic_pipeline(min_category_frequency: int) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", min_frequency=50, dtype=np.float32),
                CATEGORICAL_FEATURES,
            ),
            (
                "num",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC_FEATURES,
            ),
        ],
        sparse_threshold=0.3,
    )

    return Pipeline(
        steps=[
            ("features", SessionFeatureEngineer(min_category_frequency=min_category_frequency)),
            ("preprocess", preprocessor),
            (
                "model",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=500,
                    solver="saga",
                    n_jobs=1,
                    random_state=42,
                ),
            ),
        ]
    )


def make_hist_pipeline(min_category_frequency: int) -> Pipeline:
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                CATEGORICAL_FEATURES,
            ),
            ("num", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
        ],
        verbose_feature_names_out=False,
    )

    return Pipeline(
        steps=[
            ("features", SessionFeatureEngineer(min_category_frequency=min_category_frequency)),
            ("preprocess", preprocessor),
            (
                "model",
                HistGradientBoostingClassifier(
                    learning_rate=0.08,
                    max_iter=180,
                    max_leaf_nodes=31,
                    l2_regularization=0.05,
                    random_state=42,
                ),
            ),
        ]
    )


def choose_threshold(y_true: pd.Series, probabilities: np.ndarray) -> tuple[float, float]:
    precision, recall, thresholds = precision_recall_curve(y_true, probabilities)
    if len(thresholds) == 0:
        return 0.5, 0.0
    f1_values = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-12)
    best_idx = int(np.nanargmax(f1_values))
    return float(thresholds[best_idx]), float(f1_values[best_idx])


def evaluate_model(model: Pipeline, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    probabilities = model.predict_proba(X)[:, 1]
    return {"roc_auc": float(roc_auc_score(y, probabilities))}


def get_logistic_coefficients(model: Pipeline, top_n: int = 20) -> dict[str, list[dict[str, float | str]]]:
    preprocess = model.named_steps["preprocess"]
    classifier = model.named_steps["model"]
    feature_names = preprocess.get_feature_names_out()
    coefficients = classifier.coef_[0]
    table = pd.DataFrame({"feature": feature_names, "coefficient": coefficients})
    positive = table.sort_values("coefficient", ascending=False).head(top_n)
    negative = table.sort_values("coefficient", ascending=True).head(top_n)
    return {
        "top_positive": positive.to_dict(orient="records"),
        "top_negative": negative.to_dict(orient="records"),
    }


def train(
    sessions_path: str | Path = "ga_sessions.csv",
    hits_path: str | Path = "ga_hits.csv",
    model_dir: str | Path = "models",
    sample_size: int | None = None,
    min_category_frequency: int = 1_000,
) -> dict:
    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    # ga_hits используется только для таргета. Так я избегаю утечки будущих действий в признаки.
    df = load_dataset(sessions_path=sessions_path, hits_path=hits_path)
    if sample_size is not None and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=42).reset_index(drop=True)

    X = get_feature_frame(df)
    y = df["target"].astype(int)

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    X_train, X_valid, y_train, y_valid = train_test_split(
        X_train_full,
        y_train_full,
        test_size=0.25,
        random_state=42,
        stratify=y_train_full,
    )

    dummy = DummyClassifier(strategy="prior")
    dummy.fit(X_train, y_train)
    dummy_valid_proba = dummy.predict_proba(X_valid)[:, 1]

    candidates = {
        "logistic_regression": make_logistic_pipeline(min_category_frequency),
        "hist_gradient_boosting": make_hist_pipeline(min_category_frequency),
    }

    metrics: dict[str, dict[str, float]] = {
        "dummy_prior": {"valid_roc_auc": float(roc_auc_score(y_valid, dummy_valid_proba))}
    }
    fitted_models: dict[str, Pipeline] = {}

    for name, model in candidates.items():
        model.fit(X_train, y_train)
        valid_proba = model.predict_proba(X_valid)[:, 1]
        metrics[name] = {"valid_roc_auc": float(roc_auc_score(y_valid, valid_proba))}
        fitted_models[name] = model

    # Финальную модель выбираю только по validation ROC-AUC, test нужен для последней оценки.
    best_name = max(fitted_models, key=lambda name: metrics[name]["valid_roc_auc"])
    best_model = fitted_models[best_name]
    valid_proba = best_model.predict_proba(X_valid)[:, 1]
    threshold, valid_f1 = choose_threshold(y_valid, valid_proba)
    test_proba = best_model.predict_proba(X_test)[:, 1]
    test_pred = (test_proba >= threshold).astype(int)

    metrics[best_name]["valid_f1_at_threshold"] = valid_f1
    metrics[best_name]["test_roc_auc"] = float(roc_auc_score(y_test, test_proba))
    metrics[best_name]["test_f1_at_threshold"] = float(f1_score(y_test, test_pred))

    interpretation: dict[str, object] = {}
    if "logistic_regression" in fitted_models:
        interpretation["logistic_coefficients"] = get_logistic_coefficients(fitted_models["logistic_regression"])

    perm_sample_size = min(20_000, len(X_valid))
    X_perm = X_valid.sample(n=perm_sample_size, random_state=42)
    y_perm = y_valid.loc[X_perm.index]
    permutation = permutation_importance(
        best_model,
        X_perm,
        y_perm,
        n_repeats=3,
        random_state=42,
        scoring="roc_auc",
        n_jobs=1,
    )
    interpretation["permutation_importance"] = (
        pd.DataFrame(
            {
                "feature": RAW_FEATURES,
                "importance_mean": permutation.importances_mean,
                "importance_std": permutation.importances_std,
            }
        )
        .sort_values("importance_mean", ascending=False)
        .head(30)
        .to_dict(orient="records")
    )

    final_model = candidates[best_name]
    final_model.fit(pd.concat([X_train, X_valid]), pd.concat([y_train, y_valid]))

    model_path = model_dir / "model.joblib"
    metadata_path = model_dir / "metadata.json"
    interpretation_path = model_dir / "interpretation.json"
    joblib.dump(final_model, model_path)

    metadata = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_name": best_name,
        "threshold": threshold,
        "features": RAW_FEATURES,
        "engineered_features": MODEL_FEATURES,
        "target_rate": float(y.mean()),
        "n_rows": int(len(df)),
        "sample_size": sample_size,
        "metrics": metrics,
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    interpretation_path.write_text(json.dumps(interpretation, ensure_ascii=False, indent=2), encoding="utf-8")
    return metadata


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SberAutoSubscription conversion model.")
    parser.add_argument("--sessions", default="ga_sessions.csv", help="Path to ga_sessions.csv")
    parser.add_argument("--hits", default="ga_hits.csv", help="Path to ga_hits.csv")
    parser.add_argument("--model-dir", default="models", help="Directory for model artifacts")
    parser.add_argument("--sample-size", type=int, default=None, help="Optional sample size for quick experiments")
    parser.add_argument("--min-category-frequency", type=int, default=1_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metadata = train(
        sessions_path=args.sessions,
        hits_path=args.hits,
        model_dir=args.model_dir,
        sample_size=args.sample_size,
        min_category_frequency=args.min_category_frequency,
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
