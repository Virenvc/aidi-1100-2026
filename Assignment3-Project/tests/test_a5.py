import csv
import json
from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient
from app import create_app
from import_pluto import import_data, RAW_COLUMNS
from serving import DEFAULT_LOTS

BASE = Path(__file__).resolve().parents[1]
EXAMPLE = json.loads((BASE / "artifacts" / "example.json").read_text())
GOOD_ADDRESS = "115-02 222 St, Queens, NY 11411"
EXPECTED = {"probability": 0.59647, "class": 1, "model_version": "1.0",
            "pluto_version": "24v2", "bbl": "4112850036"}


class ServingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not DEFAULT_LOTS.is_file():
            raise FileNotFoundError("Run the PLUTO import before running tests")
        cls.app = create_app(DEFAULT_LOTS)
        cls.client = TestClient(cls.app)
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)

    def test_feature_parity(self):
        lot, features = self.app.state.service.features_for(GOOD_ADDRESS, EXAMPLE["sale_date"])
        self.assertEqual(lot["bbl"], "4112850036")
        self.assertEqual(features, EXAMPLE["features"])
        self.assertEqual(list(features), list(EXAMPLE["features"]))

    def test_good_request(self):
        response = self.client.post("/predict", json={
            "address": GOOD_ADDRESS, "sale_date": EXAMPLE["sale_date"]})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), EXPECTED)

    def test_probability_matches_saved_example(self):
        result = self.app.state.service.predict(GOOD_ADDRESS, EXAMPLE["sale_date"])
        self.assertAlmostEqual(result["probability"], EXAMPLE["probability_class_1"], places=6)
        self.assertEqual(result["class"], EXAMPLE["prediction"])

    def test_address_not_found(self):
        response = self.client.post("/predict", json={
            "address": "999999 NEVER EXISTS STREET", "sale_date": "2025-01-02"})
        self.assertEqual(response.status_code, 404)
        self.assertEqual(response.json(), {
            "detail": "Address not found. Check the Queens street address and ZIP."})

    def test_ambiguous_address(self):
        response = self.client.post("/predict", json={
            "address": "36-25 166 Street", "sale_date": "2025-01-02"})
        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.json(), {
            "detail": "Address matches multiple lots. Include the ZIP or use an unambiguous address."})

    def test_invalid_date(self):
        response = self.client.post("/predict", json={
            "address": GOOD_ADDRESS, "sale_date": "2025-02-30"})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json(), {
            "detail": "Invalid sale_date. Use YYYY-MM-DD (a valid calendar date)."})

    def test_a2_add(self):
        response = self.client.get("/add", params={"a": 2, "b": 3})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"sum": 5})


class ImportTests(unittest.TestCase):
    def test_reject_and_rerun(self):
        # Use a small isolated raw fixture to check the contract.
        good = {"borocode": "4", "block": "11285", "lot": "36",
                "bbl": "4112850036.00000000", "address": "115-02 222 STREET",
                "zipcode": "11411", "bldgclass": "B3", "lotarea": "4000",
                "bldgarea": "1240", "numfloors": "2", "yearbuilt": "1940",
                "unitsres": "2", "version": "24v2"}
        bad_area = {**good, "lot": "37", "bbl": "4112850037", "lotarea": "-1"}
        bad_bbl = {**good, "lot": "38", "bbl": "4112850036"}
        bad_zip = {**good, "lot": "39", "bbl": "4112850039", "zipcode": "123"}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "source.csv"
            output = root / "output"
            with raw.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=RAW_COLUMNS)
                writer.writeheader()
                writer.writerows([good, bad_area, bad_bbl, bad_zip, good])
            first = import_data(raw, output, demo_bad=True)
            first_bytes = (output / "lots.csv").read_bytes()
            second = import_data(raw, output, demo_bad=True)
            self.assertEqual(first, second)
            self.assertEqual(first_bytes, (output / "lots.csv").read_bytes())
            self.assertEqual(first["accepted"], 1)
            self.assertEqual(first["rejected"], 5)
            with (output / "lots.csv").open(newline="", encoding="utf-8") as file:
                self.assertEqual([row["bbl"] for row in csv.DictReader(file)], ["4112850036"])
            with (output / "rejects.csv").open(newline="", encoding="utf-8") as file:
                reasons = [row["reason"] for row in csv.DictReader(file)]
            self.assertTrue(any("invalid lotarea" in reason for reason in reasons))
            self.assertTrue(any("BBL does not match" in reason for reason in reasons))
            self.assertTrue(any("invalid ZIP" in reason for reason in reasons))
            self.assertIn("duplicate BBL", reasons)


if __name__ == "__main__":
    unittest.main()
