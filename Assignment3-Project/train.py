
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    FunctionTransformer
)

from features import FEATURE_COLUMNS

BASE = Path(__file__).resolve().parent


def load_development():
    data = pd.read_csv(
        BASE / "data/processed/development.csv",
        dtype={"zipcode": str, "bldgclass": str},
        parse_dates=["sale_date"]
    )

    data = data.sort_values(
        "sale_date"
    ).reset_index(drop=True)

    assert data["sale_date"].dt.year.eq(2025).all()
    assert data["sale_date"].dt.month.le(6).all()

    return data


def make_folds(data):
    months = data["sale_date"].dt.month
    folds = []

    for month in range(3, 7):
        train_index = np.flatnonzero(months < month)
        valid_index = np.flatnonzero(months == month)

        folds.append((train_index, valid_index))

    return folds


def make_pipeline(config):
    columns = [
        c for c in FEATURE_COLUMNS
        if c not in config["drop_features"]
    ]

    categorical = [
        c for c in columns
        if c in ["zipcode", "bldgclass"]
    ]

    numeric = [
        c for c in columns
        if c not in categorical
    ]

    area_columns = [
        c for c in numeric
        if c in ["lotarea", "bldgarea", "area_per_unit"]
    ]

    other_numeric = [
        c for c in numeric
        if c not in area_columns
    ]

    def numeric_pipeline(use_log=False):
        steps = [
            ("imputer", SimpleImputer(strategy="median"))
        ]

        if use_log:
          steps.append(
        ("log", FunctionTransformer(
            np.log1p,
            feature_names_out="one-to-one"
        ))
          )

        if config["model"] == "logistic":
            steps.append(("scaler", StandardScaler()))

        return Pipeline(steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        (
            "area",
            numeric_pipeline(config["log_transform"]),
            area_columns
        ),
        (
            "numeric",
            numeric_pipeline(),
            other_numeric
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical
        )
    ])

    seed = config["random_state"]

    if config["model"] == "benchmark":
        model = DummyClassifier(strategy="most_frequent")
        parameters = {}

    elif config["model"] == "logistic":
        model = LogisticRegression(
            max_iter=3000,
            random_state=seed
        )

        parameters = {
            "model__C": np.logspace(-3, 2, 30).tolist()
        }

    elif config["model"] == "forest":
        model = RandomForestClassifier(
            random_state=seed,
            n_jobs=1
        )

        parameters = {
            "model__n_estimators": [100, 150, 200, 300],
            "model__max_depth": [5, 10, 15, None],
            "model__min_samples_leaf": [2, 5, 10, 20],
            "model__max_features": ["sqrt", 0.5, 1.0]
        }

    else:
        raise ValueError("Unknown model type")

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    return pipeline, parameters, columns


def evaluate_folds(pipeline, X, y, folds):
    results = []

    for number, (train_idx, valid_idx) in enumerate(folds, 1):
        pipeline.fit(
            X.iloc[train_idx],
            y.iloc[train_idx]
        )

        probabilities = pipeline.predict_proba(
            X.iloc[valid_idx]
        )[:, 1]

        brier = brier_score_loss(
            y.iloc[valid_idx],
            probabilities
        )

        auc = roc_auc_score(
            y.iloc[valid_idx],
            probabilities
        )

        result = {
            "fold": number,
            "training_rows": len(train_idx),
            "validation_rows": len(valid_idx),
            "brier": float(brier),
            "roc_auc": float(auc)
        }

        results.append(result)

        print(
            f"Fold {number}: "
            f"Brier={brier:.4f}, "
            f"ROC AUC={auc:.4f}"
        )

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    config_path = Path(args.config)

    with open(config_path, encoding="utf-8") as file:
        config = json.load(file)

    print("\nRUNNING:", config["name"])

    data = load_development()
    folds = make_folds(data)

    pipeline, parameters, columns = make_pipeline(config)

    X = data[columns]
    y = data["label"]

    print("Development rows:", len(data))
    print("Features:", columns)
    print("Cross-validation folds:", len(folds))

    best_parameters = {}

    if parameters:
        print("\nStarting random search...")

        search = RandomizedSearchCV(
            pipeline,
            param_distributions=parameters,
            n_iter=config["n_iter"],
            scoring="neg_brier_score",
            cv=folds,
            random_state=config["random_state"],
            n_jobs=2,
            refit=False,
            error_score="raise"
        )

        search.fit(X, y)

        best_parameters = search.best_params_
        pipeline.set_params(**best_parameters)

        print("Best parameters:", best_parameters)

    print("\nCross-validation results:")

    fold_results = evaluate_folds(
        pipeline, X, y, folds
    )

    result = {
        "config": config,
        "features": columns,
        "best_parameters": best_parameters,
        "fold_results": fold_results,
        "mean_brier": float(np.mean([
            r["brier"] for r in fold_results
        ])),
        "mean_roc_auc": float(np.mean([
            r["roc_auc"] for r in fold_results
        ]))
    }

    result_path = config_path.with_suffix(".results.json")

    with open(result_path, "w", encoding="utf-8") as file:
        json.dump(result, file, indent=4)

    print("\nFINAL CROSS-VALIDATION RESULTS")
    print("-" * 40)
    print("Mean Brier:", round(result["mean_brier"], 4))
    print("Mean ROC AUC:", round(result["mean_roc_auc"], 4))
    print("Results saved:", result_path)
    print("EXPERIMENT COMPLETED")


if __name__ == "__main__":
    main()
