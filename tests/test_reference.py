"""Checks on the reference tables extracted from the manual (scripts/extract_reference.py)."""
from pathlib import Path

import pandas as pd
import pytest

REF = Path(__file__).resolve().parents[1] / "data" / "reference"
pytestmark = pytest.mark.skipif(not (REF / "weeks.csv").exists(), reason="run scripts/extract_reference.py first")


def test_weeks_contiguous_and_cover_data():
    w = pd.read_csv(REF / "weeks.csv", parse_dates=["start_date", "end_date"])
    assert w["week"].tolist() == list(range(1, len(w) + 1))
    assert {1, 91, 399} <= set(w["week"])
    assert ((w["end_date"] - w["start_date"]).dt.days == 6).all()
    assert w["source_page"].between(21, 28).all()


def test_sale_codes_documented_with_page():
    s = pd.read_csv(REF / "sale_codes.csv")
    documented = s[s["documented_in_pdf"]]
    assert set(documented["sale_code"]) == {"B", "C", "S"}
    assert (documented["source_page"] == 10).all()
    # Codes not in the PDF must have no definition (never filled from memory).
    assert s.loc[~s["documented_in_pdf"], "definition"].isna().all()


def test_stores_have_page_and_known_tiers():
    st = pd.read_csv(REF / "stores.csv")
    assert st["store"].is_unique
    assert st["source_page"].between(14, 19).all()
    assert set(st["price_tier"].dropna()) <= {"High", "Medium", "Low", "CubFighter"}
