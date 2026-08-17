"""
kb_lookup.py
=============
Local knowledge base loader and lookup utility.

Loads kb/disease_treatment_kb.json once on import, builds an O(1) dict.
Zero network calls — fully offline.

Usage:
    from kb.kb_lookup import get_treatment, list_classes

    info = get_treatment("tomato_early_blight")
    print(info["common_name"])
    print(info["organic_treatment"])
"""

import json
from pathlib import Path
from typing import Optional

# ─────────────────────────────────────────────────────────────────────────────
# Load on import
# ─────────────────────────────────────────────────────────────────────────────

_KB_PATH = Path(__file__).parent / "disease_treatment_kb.json"

def _load_kb(path: Path) -> dict[str, dict]:
    """Load JSON, build {class_name: entry} dict."""
    with open(path, "r", encoding="utf-8") as f:
        entries: list[dict] = json.load(f)
    return {e["class_name"]: e for e in entries}

_KB: dict[str, dict] = _load_kb(_KB_PATH)

# Fallback entry for unknown classes
_UNKNOWN_ENTRY: dict = {
    "class_name":        "__unknown__",
    "common_name":       "Unknown Disease",
    "cause":             "Not identified",
    "symptoms":          "Could not match detected class to the knowledge base.",
    "organic_treatment": ["Consult a local agricultural extension officer."],
    "chemical_treatment":["No recommendation available."],
    "prevention":        ["Practice good field hygiene.", "Monitor plants regularly."],
}


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def get_treatment(class_name: str) -> dict:
    """
    Return the knowledge base entry for `class_name`.

    Lookup is O(1) dict access.  Falls back to the __unknown__ entry if the
    class is not in the KB.  No network calls.

    Parameters
    ----------
    class_name : str
        Canonical class name as it appears in class_mapping.json
        (e.g. "tomato_early_blight").

    Returns
    -------
    dict with keys:
        class_name, common_name, cause, symptoms,
        organic_treatment (list), chemical_treatment (list), prevention (list)
    """
    # Try exact match first
    if class_name in _KB:
        return _KB[class_name]

    # Normalise: lowercase, underscores
    normalised = class_name.lower().replace(" ", "_").replace("-", "_")
    if normalised in _KB:
        return _KB[normalised]

    return _UNKNOWN_ENTRY.copy()


def list_classes() -> list[str]:
    """Return all class names present in the knowledge base."""
    return [k for k in _KB if not k.startswith("__")]


def kb_size() -> int:
    """Return number of real entries (excluding __unknown__)."""
    return len(list_classes())
