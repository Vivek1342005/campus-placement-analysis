"""Train placement classification and salary regression ML models from SQLite DBMS."""

import json
from pathlib import Path
import sqlite3
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    root_mean_squared_error,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


ROOT_DIR = Path(__file__).resolve().parent.parent
DB_PATH = ROOT_DIR / "data" / "campus_placement.db"
OUTPUTS_DIR = ROOT_DIR / "outputs"

NUMERIC_FEATURES = [
    "cgpa",
    "internships_completed",
    "coding_skill_rating",
    "communication_skill_rating",
    "aptitude_skill_rating",
    "projects_completed",
    "hackathons_participated",
    "certifications_count",
    "backlogs",
    "tenth_percentage",
    "twelfth_percentage",
]
CATEGORICAL_FEATURES = ["branch"]


def load_from_db() -> pd.DataFrame:
    """Query the unified analytical view from SQLite."""
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query("SELECT * FROM v_student_placement_full", conn)


def build_preprocessor() -> ColumnTransformer:
    """Create shared preprocessing pipeline for numeric and branch features."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(drop=None, handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def evaluate_placement_models(df: pd.DataFrame) -> dict:
    """Train and compare simple placement prediction models."""
    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df["placed_flag"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree (max_depth=5)": DecisionTreeClassifier(
            max_depth=5, min_samples_leaf=20, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=10, random_state=42, n_jobs=-1
        ),
    }

    model_results = []
    trained_pipelines = {}

    for name, estimator in candidates.items():
        pipe = Pipeline(
            steps=[("prep", build_preprocessor()), ("clf", estimator)]
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        cv_acc = cross_val_score(pipe, X, y, cv=5, scoring="accuracy").mean()
        cm = confusion_matrix(y_test, y_pred).tolist()

        metrics = {
            "model": name,
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "cv_5fold_accuracy": round(float(cv_acc), 4),
            "precision": round(float(precision_score(y_test, y_pred)), 4),
            "recall": round(float(recall_score(y_test, y_pred)), 4),
            "f1_score": round(float(f1_score(y_test, y_pred)), 4),
            "roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "confusion_matrix": cm,
        }
        model_results.append(metrics)
        trained_pipelines[name] = pipe

    # Extract Logistic Regression standardized coefficients & browser-ready weights
    lr_pipe = trained_pipelines["Logistic Regression"]
    prep = lr_pipe.named_steps["prep"]
    clf = lr_pipe.named_steps["clf"]
    feature_names = prep.get_feature_names_out().tolist()
    lr_coefs = [
        {"feature": f.replace("num__", "").replace("cat__", ""), "coef": round(float(c), 4)}
        for f, c in sorted(
            zip(feature_names, clf.coef_[0]), key=lambda x: abs(x[1]), reverse=True
        )
    ]

    # Extract Random Forest feature importances
    rf_pipe = trained_pipelines["Random Forest"]
    rf_importances = [
        {"feature": f.replace("num__", "").replace("cat__", ""), "importance": round(float(imp), 4)}
        for f, imp in sorted(
            zip(feature_names, rf_pipe.named_steps["clf"].feature_importances_),
            key=lambda x: x[1],
            reverse=True,
        )
    ]

    # Save best model and export Logistic Regression parameters for interactive predictor
    best_entry = max(model_results, key=lambda m: m["test_accuracy"])
    joblib.dump(trained_pipelines[best_entry["model"]], OUTPUTS_DIR / "best_placement_model.joblib")
    joblib.dump(lr_pipe, OUTPUTS_DIR / "logistic_placement_model.joblib")

    scaler = prep.named_transformers_["num"]
    ohe = prep.named_transformers_["cat"]
    lr_export = {
        "numeric_features": NUMERIC_FEATURES,
        "numeric_means": [round(float(v), 6) for v in scaler.mean_],
        "numeric_scales": [round(float(v), 6) for v in scaler.scale_],
        "branches": ohe.categories_[0].tolist(),
        "intercept": round(float(clf.intercept_[0]), 6),
        "weights": [round(float(w), 6) for w in clf.coef_[0]],
    }

    return {
        "train_size": len(X_train),
        "test_size": len(X_test),
        "models": model_results,
        "best_model": best_entry["model"],
        "logistic_coefficients": lr_coefs,
        "rf_feature_importances": rf_importances,
        "browser_logistic_params": lr_export,
    }


def evaluate_salary_models(df: pd.DataFrame) -> dict:
    """Train salary regression models on placed students."""
    placed = df[df["placed_flag"] == 1].copy()
    X = placed[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = placed["salary_lpa"].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200, max_depth=10, random_state=42, n_jobs=-1
        ),
    }

    reg_results = []
    trained = {}
    for name, estimator in candidates.items():
        pipe = Pipeline(steps=[("prep", build_preprocessor()), ("reg", estimator)])
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        reg_results.append(
            {
                "model": name,
                "r2_score": round(float(r2_score(y_test, y_pred)), 4),
                "rmse_lpa": round(float(root_mean_squared_error(y_test, y_pred)), 4),
                "mae_lpa": round(float(mean_absolute_error(y_test, y_pred)), 4),
            }
        )
        trained[name] = pipe

    lin_pipe = trained["Linear Regression"]
    prep = lin_pipe.named_steps["prep"]
    reg = lin_pipe.named_steps["reg"]
    scaler = prep.named_transformers_["num"]
    ohe = prep.named_transformers_["cat"]
    feature_names = prep.get_feature_names_out().tolist()

    lin_coefs = [
        {"feature": f.replace("num__", "").replace("cat__", ""), "coef_lpa": round(float(c), 4)}
        for f, c in sorted(
            zip(feature_names, reg.coef_), key=lambda x: abs(x[1]), reverse=True
        )
    ]

    joblib.dump(lin_pipe, OUTPUTS_DIR / "salary_linear_model.joblib")

    lin_export = {
        "numeric_features": NUMERIC_FEATURES,
        "numeric_means": [round(float(v), 6) for v in scaler.mean_],
        "numeric_scales": [round(float(v), 6) for v in scaler.scale_],
        "branches": ohe.categories_[0].tolist(),
        "intercept": round(float(reg.intercept_), 6),
        "weights": [round(float(w), 6) for w in reg.coef_],
    }

    return {
        "placed_train_size": len(X_train),
        "placed_test_size": len(X_test),
        "models": reg_results,
        "linear_coefficients": lin_coefs,
        "browser_linear_params": lin_export,
    }


def compute_correlations(df: pd.DataFrame) -> dict:
    """Compute Pearson correlations with placement and salary (placed only)."""
    placed_corr = (
        df[NUMERIC_FEATURES + ["placed_flag"]]
        .corr()["placed_flag"]
        .drop("placed_flag")
        .sort_values(key=abs, ascending=False)
    )
    placed_only = df[df["placed_flag"] == 1]
    salary_corr = (
        placed_only[NUMERIC_FEATURES + ["salary_lpa"]]
        .corr()["salary_lpa"]
        .drop("salary_lpa")
        .sort_values(key=abs, ascending=False)
    )
    return {
        "placement_correlations": [
            {"feature": k, "corr": round(float(v), 4)} for k, v in placed_corr.items()
        ],
        "salary_correlations": [
            {"feature": k, "corr": round(float(v), 4)} for k, v in salary_corr.items()
        ],
    }


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_from_db()
    placement_metrics = evaluate_placement_models(df)
    salary_metrics = evaluate_salary_models(df)
    correlations = compute_correlations(df)

    report = {
        "placement_models": placement_metrics,
        "salary_models": salary_metrics,
        "correlations": correlations,
    }
    out_path = OUTPUTS_DIR / "ml_results.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("=== Placement Classification Models ===")
    print(pd.DataFrame(placement_metrics["models"]).to_string(index=False))
    print("\n=== Top RF Feature Importances (Placement) ===")
    print(pd.DataFrame(placement_metrics["rf_feature_importances"]).head(8).to_string(index=False))
    print("\n=== Salary Regression Models (Placed Students) ===")
    print(pd.DataFrame(salary_metrics["models"]).to_string(index=False))
    print(f"\nSaved ML results to {out_path}")


if __name__ == "__main__":
    main()
