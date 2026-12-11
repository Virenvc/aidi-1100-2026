
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train import load_development, make_pipeline
from build_pipeline import load_pluto
from features import build_features

BASE = Path(__file__).resolve().parent
ARTIFACTS = BASE / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)


def save_json(filename, content):
    with open(ARTIFACTS / filename, "w",
              encoding="utf-8") as file:
        json.dump(content, file, indent=4, allow_nan=False)


def clean_record(record):
    result = {}

    for key, value in record.items():
        if pd.isna(value):
            result[key] = None
        elif isinstance(value, np.generic):
            result[key] = value.item()
        else:
            result[key] = value

    return result


def main():
    print("\nFINAL MODEL TRAINING")

    result_path = (
        BASE / "experiments/03_log_transform.results.json"
    )

    result = json.loads(
        result_path.read_text(encoding="utf-8")
    )

    config = result["config"]

    model, _, columns = make_pipeline(config)

    model.set_params(**result["best_parameters"])

    data = load_development()

    X = data[columns]
    y = data["label"]

    print("Selected model:", config["name"])
    print("Training rows:", len(data))

    model.fit(X, y)

    joblib.dump(
        model,
        ARTIFACTS / "model.joblib"
    )

    metadata = {
        "model_version": "1.0",
        "selected_config": config["name"],
        "model_type": "Logistic regression",
        "log_transform": True,
        "training_start": "2025-01-01",
        "training_end": "2025-06-30",
        "training_rows": len(data),
        "pluto_version": "24v2",
        "features": columns,
        "decision_threshold": 0.5,
        "cv_brier": result["mean_brier"],
        "cv_roc_auc": result["mean_roc_auc"],
        "best_parameters": result["best_parameters"]
    }

    save_json("metadata.json", metadata)

    print("Model and metadata saved.")

    # Use an actual property as an example.
    row = data.iloc[0]

    pluto = load_pluto()

    matched = pluto[
        (pluto["borough"] == row["borough"])
        & (pluto["block"] == row["block"])
        & (pluto["lot"] == row["lot"])
    ]

    assert len(matched) == 1

    raw_record = clean_record(
        matched.iloc[0].to_dict()
    )

    sale_date = row["sale_date"].strftime("%Y-%m-%d")

    generated = build_features(
        raw_record,
        sale_date
    )

    example_frame = pd.DataFrame(
        [generated],
        columns=columns
    )

    # Make sure the features match the training data.
    for column in columns:
        actual = generated[column]
        expected = row[column]

        if pd.isna(actual) and pd.isna(expected):
            continue

        if column in ["zipcode", "bldgclass"]:
            assert str(actual) == str(expected)
        else:
            assert np.isclose(actual, expected)

    probability = float(
        model.predict_proba(example_frame)[0, 1]
    )

    example = {
        "raw_pluto_record": raw_record,
        "sale_date": sale_date,
        "features": clean_record(generated),
        "probability_class_1": probability,
        "prediction": int(probability >= 0.5)
    }

    save_json("example.json", example)

    print("Example prediction saved.")
    print("Feature consistency check: PASS")

    # Check if the saved model works after loading.
    loaded = joblib.load(
        ARTIFACTS / "model.joblib"
    )

    loaded_probability = float(
        loaded.predict_proba(example_frame)[0, 1]
    )

    assert np.isclose(
        probability,
        loaded_probability
    )

    print("Saved model loading check: PASS")

    # Explain the model using development data.
    print("\nGENERATING SHAP RESULTS")

    preprocessor = model.named_steps["preprocessor"]
    classifier = model.named_steps["model"]

    background = preprocessor.transform(
        X.sample(n=min(200, len(X)), random_state=42)
    )

    sample = preprocessor.transform(
        X.sample(n=min(500, len(X)), random_state=42)
    )

    if hasattr(background, "toarray"):
        background = background.toarray()

    if hasattr(sample, "toarray"):
        sample = sample.toarray()

    feature_names = (
        preprocessor.get_feature_names_out()
    )

    explainer = shap.LinearExplainer(
        classifier,
        background
    )

    explanation = explainer(sample)

    explanation.feature_names = list(feature_names)

    importance = pd.DataFrame({
        "feature": feature_names,
        "mean_absolute_shap": np.abs(
            explanation.values
        ).mean(axis=0)
    }).sort_values(
        "mean_absolute_shap",
        ascending=False
    )

    importance.to_csv(
        ARTIFACTS / "shap_importance.csv",
        index=False
    )

    print("\nTOP 10 SHAP FEATURES")
    print(importance.head(10).to_string(index=False))

    shap.plots.bar(
        explanation,
        max_display=10,
        show=False
    )

    plt.tight_layout()
    plt.savefig(
        ARTIFACTS / "shap_importance.png",
        dpi=200,
        bbox_inches="tight"
    )
    plt.close()

    shap.plots.beeswarm(
        explanation,
        max_display=10,
        show=False
    )

    plt.tight_layout()
    plt.savefig(
        ARTIFACTS / "shap_beeswarm.png",
        dpi=200,
        bbox_inches="tight"
    )
    plt.close()

    print("\nFINAL MODEL AND SHAP COMPLETED")


if __name__ == "__main__":
    main()
