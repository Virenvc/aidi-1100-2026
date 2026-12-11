
import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BASE = Path(__file__).resolve().parent
ARTIFACTS = BASE / "artifacts"
ARTIFACTS.mkdir(exist_ok=True)

development = pd.read_csv(
    BASE / "data/processed/development.csv"
)

holdout = pd.read_csv(
    BASE / "data/processed/holdout.csv"
)

metadata = json.loads(
    (ARTIFACTS / "metadata.json").read_text(
        encoding="utf-8"
    )
)

features = metadata["features"]


def calculate_psi(expected, actual):
    expected = np.maximum(expected, 0.0001)
    actual = np.maximum(actual, 0.0001)

    expected = expected / expected.sum()
    actual = actual / actual.sum()

    return float(
        np.sum(
            (actual - expected)
            * np.log(actual / expected)
        )
    )


def numerical_psi(reference, current):
    reference = pd.to_numeric(
        reference, errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)

    current = pd.to_numeric(
        current, errors="coerce"
    ).replace([np.inf, -np.inf], np.nan)

    valid = reference.dropna()

    if valid.empty:
        return categorical_psi(reference, current)

    edges = np.unique(
        np.quantile(valid, np.linspace(0, 1, 11))
    )

    if len(edges) == 1:
        return categorical_psi(reference, current)

    edges[0] = -np.inf
    edges[-1] = np.inf

    reference_counts = np.histogram(
        reference.dropna(), bins=edges
    )[0]

    current_counts = np.histogram(
        current.dropna(), bins=edges
    )[0]

    # Include missing values as a separate group.
    reference_counts = np.append(
        reference_counts, reference.isna().sum()
    )

    current_counts = np.append(
        current_counts, current.isna().sum()
    )

    return calculate_psi(
        reference_counts / len(reference),
        current_counts / len(current)
    )


def categorical_psi(reference, current):
    reference = reference.astype("string").fillna(
        "__MISSING__"
    )

    current = current.astype("string").fillna(
        "__MISSING__"
    )

    categories = sorted(
        set(reference) | set(current)
    )

    expected = reference.value_counts(
        normalize=True
    ).reindex(categories, fill_value=0)

    actual = current.value_counts(
        normalize=True
    ).reindex(categories, fill_value=0)

    return calculate_psi(
        expected.to_numpy(),
        actual.to_numpy()
    )


def drift_status(score):
    if score < 0.10:
        return "Low drift"
    elif score < 0.25:
        return "Moderate drift"
    else:
        return "High drift"


results = []

print("\nPSI ANALYSIS")
print("-" * 55)
print("Development records:", len(development))
print("Holdout records:", len(holdout))
print("-" * 55)

for feature in features:

    if feature in ["zipcode", "bldgclass"]:
        score = categorical_psi(
            development[feature],
            holdout[feature]
        )
    else:
        score = numerical_psi(
            development[feature],
            holdout[feature]
        )

    status = drift_status(score)

    results.append({
        "feature": feature,
        "psi": score,
        "status": status
    })

    print(
        f"{feature:20} | "
        f"PSI: {score:.4f} | {status}"
    )


results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "psi", ascending=False
)

results_df.to_csv(
    ARTIFACTS / "psi_results.csv",
    index=False
)

# Create a graph showing feature drift.
plot_data = results_df.sort_values("psi")

plt.figure(figsize=(10, 6))

plt.barh(
    plot_data["feature"],
    plot_data["psi"],
    color="steelblue"
)

plt.axvline(
    0.10,
    color="orange",
    linestyle="--",
    label="Moderate drift"
)

plt.axvline(
    0.25,
    color="red",
    linestyle="--",
    label="High drift"
)

plt.xlabel("PSI Score")
plt.ylabel("Property Feature")
plt.title("Feature Drift: Development vs Holdout")
plt.legend()
plt.tight_layout()

plt.savefig(
    ARTIFACTS / "psi_drift.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close()

print("-" * 55)
print("Results saved: artifacts/psi_results.csv")
print("Graph saved: artifacts/psi_drift.png")
print("PSI ANALYSIS COMPLETED")
