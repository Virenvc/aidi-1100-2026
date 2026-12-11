
import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    brier_score_loss,
    roc_auc_score,
    accuracy_score,
    confusion_matrix,
    classification_report
)


BASE = Path(__file__).resolve().parent
ARTIFACTS = BASE / "artifacts"


def main():

    print("\nFINAL HOLDOUT EVALUATION")
    print("-" * 50)

    # Load the saved model.
    model = joblib.load(
        ARTIFACTS / "model.joblib"
    )

    metadata = json.loads(
        (ARTIFACTS / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    # Read the July to December data.
    holdout = pd.read_csv(
        BASE / "data/processed/holdout.csv"
    )

    features = metadata["features"]

    X = holdout[features]
    y = holdout["label"]

    # Check the holdout dataset.
    assert len(holdout) == 4144
    assert set(y.unique()) == {0, 1}

    dates = pd.to_datetime(
        holdout["sale_date"]
    )

    assert dates.between(
        "2025-07-01", "2025-12-31"
    ).all()

    # Use the saved model without training again.
    probabilities = model.predict_proba(X)[
        :, list(model.classes_).index(1)
    ]

    threshold = metadata["decision_threshold"]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    # Calculate the final scores.
    brier = brier_score_loss(
        y, probabilities
    )

    auc = roc_auc_score(
        y, probabilities
    )

    accuracy = accuracy_score(
        y, predictions
    )

    matrix = confusion_matrix(
        y, predictions, labels=[0, 1]
    )

    cv_brier = metadata["cv_brier"]
    cv_auc = metadata["cv_roc_auc"]

    print("Selected model:",
          metadata["selected_config"])

    print("Holdout records:", len(holdout))
    print("Decision threshold:", threshold)

    print("\nFINAL RESULTS")
    print("-" * 50)

    print(f"CV Brier score:      {cv_brier:.4f}")
    print(f"Holdout Brier score: {brier:.4f}")

    print(f"CV ROC AUC:          {cv_auc:.4f}")
    print(f"Holdout ROC AUC:     {auc:.4f}")

    print(f"Holdout accuracy:    {accuracy:.4f}")

    print("\nCONFUSION MATRIX")
    print(matrix)

    print("\nCLASSIFICATION REPORT")

    print(
        classification_report(
            y,
            predictions,
            zero_division=0
        )
    )

    # Save the results for the final report.
    results = {
        "selected_model": metadata["selected_config"],
        "holdout_start": "2025-07-01",
        "holdout_end": "2025-12-31",
        "holdout_records": len(holdout),
        "decision_threshold": threshold,
        "cv_brier": float(cv_brier),
        "holdout_brier": float(brier),
        "cv_roc_auc": float(cv_auc),
        "holdout_roc_auc": float(auc),
        "holdout_accuracy": float(accuracy),
        "brier_difference": float(brier - cv_brier),
        "roc_auc_difference": float(auc - cv_auc),
        "confusion_matrix": matrix.tolist()
    }

    with open(
        ARTIFACTS / "holdout_results.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            results,
            file,
            indent=4
        )

    print("-" * 50)
    print("Results saved: artifacts/holdout_results.json")
    print("FINAL HOLDOUT EVALUATION COMPLETED")


if __name__ == "__main__":
    main()
