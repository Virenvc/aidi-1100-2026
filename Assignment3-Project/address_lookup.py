"""Exact normalized street-address lookup, with optional ZIP disambiguation."""
import re

SUFFIXES = {
    "ST": "STREET", "AVE": "AVENUE", "RD": "ROAD",
    "BLVD": "BOULEVARD", "PL": "PLACE", "DR": "DRIVE",
    "CT": "COURT", "LN": "LANE", "TER": "TERRACE",
    "PKWY": "PARKWAY",
}


def normalize_address(address):
    words = address.upper().replace(".", "").split()
    if words:
        words[-1] = SUFFIXES.get(words[-1], words[-1])
    return " ".join(words)


def split_address(address):
    # Bare street address or street, Queens, NY [ZIP].
    parts = [part.strip() for part in address.split(",")]
    if len(parts) == 1:
        return normalize_address(parts[0]), None
    if len(parts) == 3 and parts[1].upper() == "QUEENS":
        match = re.fullmatch(r"NY(?:\s+(\d{5}))?", parts[2], re.IGNORECASE)
        if match:
            return normalize_address(parts[0]), match.group(1)
    return None, None
