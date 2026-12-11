from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from features import build_features, FEATURE_COLUMNS


BASE = Path(__file__).resolve().parent
RAW = BASE / "data" / "raw"
OUTPUT = BASE / "data" / "processed"

OUTPUT.mkdir(parents=True, exist_ok=True)


def load_sales(year):
    path = RAW / f"{year}_queens.xlsx"

    sales = pd.read_excel(path, skiprows=6)

    sales.columns = (
        sales.columns.astype(str)
        .str.strip()
        .str.upper()
    )

    sales = sales.rename(columns={
        "BOROUGH": "borough",
        "BLOCK": "block",
        "LOT": "lot",
        "BUILDING CLASS CATEGORY": "category",
        "SALE PRICE": "sale_price",
        "SALE DATE": "sale_date"
    })

    for column in ["borough", "block", "lot", "sale_price"]:
        sales[column] = pd.to_numeric(
            sales[column], errors="coerce"
        )

    sales["sale_date"] = pd.to_datetime(
        sales["sale_date"], errors="coerce"
    ).dt.normalize()

    print(f"{year} raw sales: {len(sales):,}")

    # Keep eligible residential sales.
    category = sales["category"].astype(str).str.strip()

    sales = sales[
        category.str.startswith(("01", "02", "03"))
        & (sales["sale_price"] >= 10000)
        & (sales["borough"] == 4)
        & (sales["sale_date"].dt.year == year)
    ].copy()

    sales = sales.dropna(
        subset=["borough", "block", "lot", "sale_date"]
    )

    print(f"{year} after filters: {len(sales):,}")

    return sales[
        ["borough", "block", "lot",
         "sale_price", "sale_date"]
    ]


def load_pluto():
    columns = [
        "borocode",
        "block",
        "lot",
        "zipcode",
        "lotarea",
        "bldgarea",
        "numfloors",
        "yearbuilt",
        "bldgclass",
        "unitsres"
    ]

    path = RAW / "nyc_pluto_24v2_csv.zip"

    with ZipFile(path) as archive:
        with archive.open("pluto_24v2.csv") as file:
            pluto = pd.read_csv(
                file,
                usecols=columns,
                low_memory=False
            )

    pluto = pluto.rename(
        columns={"borocode": "borough"}
    )

    pluto = pluto[pluto["borough"] == 4].copy()

    pluto["zipcode"] = pd.to_numeric(
        pluto["zipcode"], errors="coerce"
    )

    keys = ["borough", "block", "lot"]

    if pluto.duplicated(keys).any():
        raise ValueError("Duplicate PLUTO lot keys found.")

    print(f"Queens PLUTO records: {len(pluto):,}")

    return pluto


def create_labels(sales):
    sales = sales.sort_values("sale_date").reset_index(drop=True)

    rows = []

    for zipcode, group in sales.groupby("zipcode"):
        group = group.sort_values("sale_date")

        dates = group["sale_date"].to_numpy(
            dtype="datetime64[ns]"
        )

        prices = group["sale_price"].to_numpy()

        for _, row in group.iterrows():
            sale_date = row["sale_date"]

            if sale_date.year != 2025:
                continue

            start_date = sale_date - pd.DateOffset(years=1)

            # Include the previous 12 months.
            # Exclude the current sale date.
            left = np.searchsorted(
                dates,
                start_date.to_datetime64(),
                side="left"
            )

            right = np.searchsorted(
                dates,
                sale_date.to_datetime64(),
                side="left"
            )

            comparison_prices = prices[left:right]

            if len(comparison_prices) < 20:
                continue

            median_price = float(
                np.median(comparison_prices)
            )

            label = int(
                row["sale_price"] > median_price
            )

            features = build_features(row, sale_date)

            rows.append({
                "borough": int(row["borough"]),
                "block": int(row["block"]),
                "lot": int(row["lot"]),
                "sale_date": sale_date,
                **features,
                "comparison_count": len(comparison_prices),
                "comparison_median": median_price,
                "sale_price": row["sale_price"],
                "label": label
            })

    return pd.DataFrame(rows).sort_values(
        "sale_date"
    ).reset_index(drop=True)


def main():
    print("\nSTARTING TRAINING DATA PIPELINE\n")

    sales_2024 = load_sales(2024)
    sales_2025 = load_sales(2025)

    sales = pd.concat(
        [sales_2024, sales_2025],
        ignore_index=True
    )

    pluto = load_pluto()

    joined = sales.merge(
        pluto,
        on=["borough", "block", "lot"],
        how="inner",
        validate="many_to_one"
    )

    # Keep valid five-digit ZIP codes.
    joined = joined[
        joined["zipcode"].between(10000, 99999)
        & (joined["zipcode"] % 1 == 0)
    ].copy()

    joined_2024 = joined[
        joined["sale_date"].dt.year == 2024
    ]

    joined_2025 = joined[
        joined["sale_date"].dt.year == 2025
    ]

    print(f"2024 eligible joined: {len(joined_2024):,}")
    print(f"2025 eligible joined: {len(joined_2025):,}")

    print("\nCreating labels and features...")

    labelled = create_labels(joined)

    development = labelled[
        labelled["sale_date"].dt.month <= 6
    ]

    holdout = labelled[
        labelled["sale_date"].dt.month >= 7
    ]

    labelled.to_csv(
        OUTPUT / "labelled_sales.csv", index=False
    )

    development.to_csv(
        OUTPUT / "development.csv", index=False
    )

    holdout.to_csv(
        OUTPUT / "holdout.csv", index=False
    )

    print("\nREFERENCE CHECKS")
    print("-" * 45)

    checks = [
        ("2025 eligible joined", len(joined_2025), 7908),
        ("Total labelled rows", len(labelled), 7894),
        ("January-June rows", len(development), 3750),
        ("January-June class 1 (%)",
         round(development["label"].mean() * 100, 1), 54.1),
        ("July-December rows", len(holdout), 4144),
        ("July-December class 1 (%)",
         round(holdout["label"].mean() * 100, 1), 53.1)
    ]

    all_passed = True

    for name, actual, expected in checks:
        passed = actual == expected
        status = "PASS" if passed else "FAIL"

        if not passed:
            all_passed = False

        print(
            f"{status} | {name}: "
            f"{actual} (expected {expected})"
        )

    print("-" * 45)

    if all_passed:
        print("ALL REFERENCE CHECKS PASSED")
    else:
        print("CHECK FAILED: investigate before training.")

    print("\nFiles saved in data/processed/")
    print("Pipeline completed.")

    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()