"""Import PLUTO 24v2 into a validated Queens-only serving snapshot."""
import argparse
import csv
import math
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
from pathlib import Path
import re
from zipfile import ZipFile
from io import TextIOWrapper
from address_lookup import normalize_address

BASE = Path(__file__).resolve().parent
DEFAULT_OUT = BASE / "data" / "serving"
NUMERIC = ["lotarea", "bldgarea", "numfloors", "yearbuilt", "unitsres"]
RAW_COLUMNS = ["borocode", "block", "lot", "bbl", "address", "zipcode",
               "bldgclass", *NUMERIC, "version"]
CLEAN_COLUMNS = ["bbl", "borough", "block", "lot", "address", "zipcode",
                 "bldgclass", *NUMERIC, "pluto_version"]


def integer(value, name, low, high):
    try:
        number = Decimal(value)
        if not number.is_finite() or number != number.to_integral_value():
            raise ValueError
        result = int(number)
        if not low <= result <= high:
            raise ValueError
        return result
    except (InvalidOperation, TypeError, ValueError, OverflowError):
        raise ValueError(f"invalid {name}") from None


def nullable_number(value, name):
    if value is None or not value.strip():
        return ""
    try:
        number = Decimal(value)
        if not number.is_finite() or number < 0:
            raise ValueError
        result = float(number)
        if not math.isfinite(result):
            raise ValueError
        if name in {"yearbuilt", "unitsres"} and number != number.to_integral_value():
            raise ValueError
        if name == "yearbuilt" and number > 9999:
            raise ValueError
        return result
    except (InvalidOperation, TypeError, ValueError, OverflowError):
        raise ValueError(f"invalid {name}: expected a finite non-negative number") from None


def validate_record(row):
    borough = integer(row["borocode"], "borough", 1, 5)
    block = integer(row["block"], "block", 1, 99999)
    lot = integer(row["lot"], "lot", 1, 9999)
    bbl = f"{borough}{block:05d}{lot:04d}"
    if integer(row["bbl"], "BBL", 1000000000, 5999999999) != int(bbl):
        raise ValueError("BBL does not match borough, block and lot")
    if row["version"] != "24v2":
        raise ValueError("expected PLUTO version 24v2")
    address = normalize_address(row["address"])
    if not address:
        raise ValueError("missing address")
    zipcode = row["zipcode"].strip()
    if not re.fullmatch(r"[1-9][0-9]{4}", zipcode):
        raise ValueError("invalid ZIP: expected five digits")
    building_class = row["bldgclass"].strip()
    if building_class and not re.fullmatch(r"[A-Z][A-Z0-9]", building_class):
        raise ValueError("invalid building class")
    return {"bbl": bbl, "borough": borough, "block": block, "lot": lot,
            "address": address, "zipcode": zipcode, "bldgclass": building_class,
            **{column: nullable_number(row[column], column) for column in NUMERIC},
            "pluto_version": row["version"]}


@contextmanager
def open_source(path):
    if path.suffix.lower() == ".zip":
        with ZipFile(path) as archive:
            files = [name for name in archive.namelist()
                     if Path(name).name.lower() == "pluto_24v2.csv"]
            if len(files) != 1:
                raise ValueError("ZIP must contain one pluto_24v2.csv")
            with archive.open(files[0]) as raw:
                with TextIOWrapper(raw, encoding="utf-8-sig", newline="") as file:
                    yield file
    else:
        with path.open(encoding="utf-8-sig", newline="") as file:
            yield file


def import_data(source, output=DEFAULT_OUT, demo_bad=False):
    source, output = Path(source), Path(output)
    output.mkdir(parents=True, exist_ok=True)
    clean_tmp, rejects_tmp = output / "lots.tmp", output / "rejects.tmp"
    seen = set()
    accepted = rejected = skipped = 0
    try:
        with open_source(source) as raw, \
                clean_tmp.open("w", newline="", encoding="utf-8") as clean, \
                rejects_tmp.open("w", newline="", encoding="utf-8") as rejects:
            reader = csv.DictReader(raw)
            missing = set(RAW_COLUMNS) - set(reader.fieldnames or [])
            if missing:
                raise ValueError(f"Missing columns: {sorted(missing)}")
            clean_writer = csv.DictWriter(clean, fieldnames=CLEAN_COLUMNS)
            bad_writer = csv.DictWriter(rejects, fieldnames=["source_row", "reason", *RAW_COLUMNS])
            clean_writer.writeheader()
            bad_writer.writeheader()

            def handle(row, line):
                nonlocal accepted, rejected, skipped
                try:
                    borough = integer(row["borocode"], "borough", 1, 5)
                    if borough != 4:
                        skipped += 1
                        return
                    record = validate_record(row)
                    if record["bbl"] in seen:
                        raise ValueError("duplicate BBL")
                    seen.add(record["bbl"])
                    clean_writer.writerow(record)
                    accepted += 1
                except (ValueError, TypeError, AttributeError) as error:
                    bad_writer.writerow({"source_row": line, "reason": str(error),
                                         **{column: row.get(column, "") for column in RAW_COLUMNS}})
                    rejected += 1

            for line, row in enumerate(reader, start=2):
                handle(row, line)
            if demo_bad:
                # Deliberately invalid test row; never modify the real source.
                bad = dict.fromkeys(RAW_COLUMNS, "")
                bad.update(borocode="4", block="99999", lot="9999",
                           bbl="4999999999", address="DEMO BAD RECORD",
                           zipcode="ABC", version="24v2", lotarea="100")
                handle(bad, "DEMO_BAD")
        if accepted == 0:
            raise ValueError("No valid Queens lots: import not published")
        # Replace instead of append, so reruns are idempotent.
        clean_tmp.replace(output / "lots.csv")
        rejects_tmp.replace(output / "rejects.csv")
    finally:
        clean_tmp.unlink(missing_ok=True)
        rejects_tmp.unlink(missing_ok=True)
    return {"accepted": accepted, "rejected": rejected, "skipped_other_boroughs": skipped}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--demo-bad", action="store_true")
    args = parser.parse_args()
    print(import_data(args.source, args.output, args.demo_bad))
    print("Clean data:", args.output / "lots.csv")
    print("Rejected records:", args.output / "rejects.csv")


if __name__ == "__main__":
    main()
