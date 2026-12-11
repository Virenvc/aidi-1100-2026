import math
from datetime import datetime

FEATURE_COLUMNS = [
    "zipcode",
    "lotarea",
    "bldgarea",
    "numfloors",
    "building_age",
    "bldgclass",
    "area_per_unit"
]


def to_number(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else float("nan")
    except (ValueError, TypeError):
        return float("nan")


def build_features(record, sale_date):
    if isinstance(sale_date, str):
        sale_date = datetime.fromisoformat(sale_date)

    year_built = to_number(record.get("yearbuilt"))
    building_area = to_number(record.get("bldgarea"))
    residential_units = to_number(record.get("unitsres"))

    # Treat unknown or invalid building years as missing.
    if 0 < year_built <= sale_date.year:
        building_age = sale_date.year - year_built
    else:
        building_age = float("nan")

    # Avoid dividing by zero.
    if residential_units > 0:
        area_per_unit = building_area / residential_units
    else:
        area_per_unit = float("nan")

    zipcode = to_number(record.get("zipcode"))

    return {
        "zipcode": str(int(zipcode)) if math.isfinite(zipcode) else None,
        "lotarea": to_number(record.get("lotarea")),
        "bldgarea": building_area,
        "numfloors": to_number(record.get("numfloors")),
        "building_age": building_age,
        "bldgclass": record.get("bldgclass"),
        "area_per_unit": area_per_unit
    }