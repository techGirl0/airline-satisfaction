"""Reusable training and export script for the Airline Passenger Satisfaction app.

Reproduces the five models evaluated in the notebook (Logistic Regression,
Decision Tree Default/Tuned, Random Forest Default/Tuned), computes 5-fold CV
and test-set evaluation metrics, ROC/PR curves, confusion matrices, and feature
importances, and exports:
  - artifacts/rf_tuned_pipeline.joblib  (production tuned Random Forest pipeline)
  - artifacts/model_metrics.json        (evaluation summary for the Streamlit dashboard)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import (
    build_linear_preprocessor,
    build_tree_preprocessor,
    split_features_target,
)

DATA_DIR = REPO_ROOT / "datasets"
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "rf_tuned_pipeline.joblib"
METRICS_PATH = ARTIFACTS_DIR / "model_metrics.json"

RF_TUNED_PARAMS = {
    "n_estimators": 300,
    "max_depth": 25,
    "min_samples_leaf": 2,
    "min_samples_split": 2,
    "max_features": 0.5,
    "oob_score": True,
    "random_state": 42,
    "n_jobs": -1,
}

DT_TUNED_PARAMS = {
    "criterion": "entropy",
    "max_depth": 18,
    "min_samples_leaf": 50,
    "min_samples_split": 2,
    "random_state": 42,
}


def build_rf_tuned_pipeline() -> Pipeline:
    """Build the winning tuned Random Forest pipeline."""
    return Pipeline(
        [
            ("prep", build_tree_preprocessor()),
            ("model", RandomForestClassifier(**RF_TUNED_PARAMS)),
        ]
    )


def build_all_pipelines() -> dict[str, Pipeline]:
    """Build all five models compared in the notebook."""
    return {
        "Logistic Regression": Pipeline(
            [
                ("prep", build_linear_preprocessor()),
                ("model", LogisticRegression(max_iter=1000)),
            ]
        ),
        "Decision Tree": Pipeline(
            [
                ("prep", build_tree_preprocessor()),
                ("model", DecisionTreeClassifier(random_state=42)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("prep", build_tree_preprocessor()),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=100,
                        oob_score=True,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Decision Tree (Tuned)": Pipeline(
            [
                ("prep", build_tree_preprocessor()),
                ("model", DecisionTreeClassifier(**DT_TUNED_PARAMS)),
            ]
        ),
        "Random Forest (Tuned)": build_rf_tuned_pipeline(),
    }


def _downsample_curve(x: np.ndarray, y: np.ndarray, max_points: int = 200) -> tuple[list[float], list[float]]:
    """Uniformly subsample a curve while preserving endpoints."""
    if len(x) <= max_points:
        return [round(float(v), 5) for v in x], [round(float(v), 5) for v in y]
    idx = np.linspace(0, len(x) - 1, max_points, dtype=int)
    return [round(float(x[i]), 5) for i in idx], [round(float(y[i]), 5) for i in idx]


def train_rf_only(
    train_path: Path = DATA_DIR / "train.csv",
    save_path: Path | None = MODEL_PATH,
) -> Pipeline:
    """Train only the winning Random Forest pipeline (used as a fast fallback)."""
    train_df = pd.read_csv(train_path)
    X_train, y_train = split_features_target(train_df)
    pipe = build_rf_tuned_pipeline()
    pipe.fit(X_train, y_train)
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, save_path, compress=3)
    return pipe


def train_and_export(
    train_path: Path = DATA_DIR / "train.csv",
    test_path: Path = DATA_DIR / "test.csv",
    artifacts_dir: Path = ARTIFACTS_DIR,
    skip_cv: bool = False,
) -> dict:
    """Train all 5 models, evaluate on 5-fold CV and test set, and export artifacts."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    X_train, y_train = split_features_target(train_df)
    X_test, y_test = split_features_target(test_df)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {"accuracy": "accuracy", "f1": "f1", "roc_auc": "roc_auc"}

    pipelines = build_all_pipelines()
    model_results: dict[str, dict] = {}
    best_pipeline: Pipeline | None = None

    for name, pipe in pipelines.items():
        print(f"Training & evaluating: {name} ...")
        entry: dict = {}

        if not skip_cv:
            cv_scores = cross_validate(
                pipe,
                X_train,
                y_train,
                cv=cv,
                scoring=scoring,
                return_train_score=True,
                n_jobs=-1,
            )
            entry["train_accuracy"] = round(float(cv_scores["train_accuracy"].mean()), 4)
            entry["cv_accuracy"] = round(float(cv_scores["test_accuracy"].mean()), 4)
            entry["cv_f1"] = round(float(cv_scores["test_f1"].mean()), 4)
            entry["cv_roc_auc"] = round(float(cv_scores["test_roc_auc"].mean()), 4)
            entry["train_cv_gap"] = round(
                entry["train_accuracy"] - entry["cv_accuracy"], 4
            )

        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]

        entry["test_accuracy"] = round(float(accuracy_score(y_test, y_pred)), 4)
        entry["test_precision"] = round(float(precision_score(y_test, y_pred)), 4)
        entry["test_recall"] = round(float(recall_score(y_test, y_pred)), 4)
        entry["test_f1"] = round(float(f1_score(y_test, y_pred)), 4)
        entry["test_roc_auc"] = round(float(roc_auc_score(y_test, y_proba)), 4)
        entry["test_pr_auc"] = round(float(average_precision_score(y_test, y_proba)), 4)

        cm = confusion_matrix(y_test, y_pred)
        entry["confusion_matrix"] = cm.tolist()

        fpr, tpr, _ = roc_curve(y_test, y_proba)
        fpr_s, tpr_s = _downsample_curve(fpr, tpr)
        entry["roc_curve"] = {"fpr": fpr_s, "tpr": tpr_s}

        prec, rec, _ = precision_recall_curve(y_test, y_proba)
        # precision_recall_curve returns recall descending; reverse for clean plotting
        rec_s, prec_s = _downsample_curve(rec[::-1], prec[::-1])
        entry["pr_curve"] = {"recall": rec_s, "precision": prec_s}

        model_step = pipe.named_steps["model"]
        if hasattr(model_step, "oob_score_"):
            entry["oob_score"] = round(float(model_step.oob_score_), 4)
        if hasattr(model_step, "get_depth"):
            entry["tree_depth"] = int(model_step.get_depth())
            entry["tree_leaves"] = int(model_step.get_n_leaves())

        model_results[name] = entry
        if name == "Random Forest (Tuned)":
            best_pipeline = pipe

        print(
            f"  Test Acc={entry['test_accuracy']:.4f} | "
            f"F1={entry['test_f1']:.4f} | ROC-AUC={entry['test_roc_auc']:.4f}"
        )

    assert best_pipeline is not None

    # Save production pipeline with compression
    model_out = artifacts_dir / MODEL_PATH.name
    joblib.dump(best_pipeline, model_out, compress=3)
    size_mb = model_out.stat().st_size / (1024 * 1024)
    print(f"Saved tuned Random Forest pipeline to {model_out} ({size_mb:.2f} MB)")

    # Extract MDI feature importances from tuned RF
    prep = best_pipeline.named_steps["prep"]
    rf_model = best_pipeline.named_steps["model"]
    encoded_names = list(prep.get_feature_names_out())
    mdi_imp = sorted(
        [
            {"feature": str(feat), "importance": round(float(val), 5)}
            for feat, val in zip(encoded_names, rf_model.feature_importances_)
        ],
        key=lambda d: d["importance"],
        reverse=True,
    )

    # Compute permutation feature importance on a stratified test sample (fast & unbiased)
    print("Computing permutation feature importance on test set ...")
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(X_test), size=min(8000, len(X_test)), replace=False)
    perm = permutation_importance(
        best_pipeline,
        X_test.iloc[sample_idx],
        y_test.iloc[sample_idx],
        n_repeats=5,
        scoring="roc_auc",
        random_state=42,
        n_jobs=-1,
    )
    perm_imp = sorted(
        [
            {
                "feature": str(col),
                "importance_mean": round(float(mean), 5),
                "importance_std": round(float(std), 5),
            }
            for col, mean, std in zip(
                X_test.columns, perm.importances_mean, perm.importances_std
            )
        ],
        key=lambda d: d["importance_mean"],
        reverse=True,
    )

    payload = {
        "metadata": {
            "best_model": "Random Forest (Tuned)",
            "best_params": {k: v for k, v in RF_TUNED_PARAMS.items() if k != "n_jobs"},
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "positive_rate_train": round(float(y_train.mean()), 4),
            "positive_rate_test": round(float(y_test.mean()), 4),
            "sklearn_version": sklearn.__version__,
            "model_size_mb": round(size_mb, 2),
        },
        "models": model_results,
        "feature_importance_mdi": mdi_imp,
        "feature_importance_permutation": perm_imp,
    }

    metrics_out = artifacts_dir / METRICS_PATH.name
    metrics_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved evaluation metrics to {metrics_out}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and export Airline Satisfaction models.")
    parser.add_argument(
        "--skip-cv",
        action="store_true",
        help="Skip 5-fold cross-validation for faster local testing.",
    )
    args = parser.parse_args()
    train_and_export(skip_cv=args.skip_cv)


if __name__ == "__main__":
    main()
