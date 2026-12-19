"""Load the imported data and A4 model; share A4's feature function."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from address_lookup import split_address
from features import FEATURE_COLUMNS, build_features

BASE = Path(__file__).resolve().parent
DEFAULT_LOTS = BASE / "data" / "serving" / "lots.csv"
DEFAULT_ARTIFACTS = BASE / "artifacts"


class AddressNotFound(Exception):
    pass


class AmbiguousAddress(Exception):
    pass


class PredictionService:
    def __init__(self, lots_path=DEFAULT_LOTS, artifacts=DEFAULT_ARTIFACTS):
        artifacts = Path(artifacts)
        self.metadata = json.loads((artifacts / "metadata.json").read_text(encoding="utf-8"))
        if self.metadata["features"] != FEATURE_COLUMNS:
            raise ValueError("Model metadata does not match the A4 feature module")
        self.model = joblib.load(artifacts / "model.joblib")
        if list(self.model.feature_names_in_) != self.metadata["features"]:
            raise ValueError("Saved model columns do not match metadata")
        if list(self.model.classes_) != [0, 1]:
            raise ValueError("Expected model classes 0 and 1")
        self.lots = pd.read_csv(lots_path, dtype={"bbl": str, "zipcode": str,
                                                 "address": str, "bldgclass": str,
                                                 "pluto_version": str}, keep_default_na=True)
        if self.lots["bbl"].duplicated().any():
            raise ValueError("Duplicate BBL in clean data")
        if set(self.lots["pluto_version"]) != {self.metadata["pluto_version"]}:
            raise ValueError("Imported PLUTO version does not match the model")
        self.address_index = self.lots.groupby("address").indices

    def find_lot(self, address):
        normalized, zipcode = split_address(address)
        indices = self.address_index.get(normalized, [])
        matches = self.lots.iloc[indices]
        if zipcode:
            matches = matches[matches["zipcode"] == zipcode]
        if len(matches) == 0:
            raise AddressNotFound
        if len(matches) > 1:
            raise AmbiguousAddress
        return matches.iloc[0].to_dict()

    def features_for(self, address, sale_date):
        lot = self.find_lot(address)
        # One feature module for both training and serving.
        return lot, build_features(lot, sale_date)

    def predict(self, address, sale_date):
        lot, features = self.features_for(address, sale_date)
        frame = pd.DataFrame([features], columns=self.metadata["features"])
        probability = float(self.model.predict_proba(frame)[0, 1])
        if not np.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Invalid model probability")
        return {"probability": round(probability, 6),
                "class": int(probability >= self.metadata["decision_threshold"]),
                "model_version": self.metadata["model_version"],
                "pluto_version": lot["pluto_version"],
                "bbl": lot["bbl"]}
