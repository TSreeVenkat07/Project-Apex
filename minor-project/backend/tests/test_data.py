"""Unit tests for data parsing and cleaning."""

import pandas as pd
from src.data import clean_house_data, parse_bhk, parse_sqft


def test_parse_bhk():
    assert parse_bhk("2 BHK") == 2
    assert parse_bhk("4 Bedroom") == 4
    assert parse_bhk("1 RK") == 1
    assert parse_bhk(None) is None
    assert parse_bhk("Studio") is None


def test_parse_sqft():
    assert parse_sqft("1200") == 1200.0
    assert parse_sqft("2100 - 2850") == 2475.0
    assert parse_sqft("34.46Sq. Meter") is None
    assert parse_sqft("1Perch") is None
    assert parse_sqft(None) is None


def test_clean_house_data_removes_invalid_and_outliers():
    raw = pd.DataFrame(
        [
            {"location": "Whitefield", "size": "2 BHK", "total_sqft": "1200", "bath": 2, "price": 75.0},
            {"location": "Whitefield", "size": "2 BHK", "total_sqft": "1200", "bath": 2, "price": 75.0},  # duplicate
            {"location": "Whitefield", "size": "3 BHK", "total_sqft": "600", "bath": 2, "price": 40.0},   # < 300 sqft/bhk
            {"location": "Whitefield", "size": "2 BHK", "total_sqft": "1200", "bath": 5, "price": 80.0},  # bath > bhk + 2
            {"location": "Whitefield", "size": "2 BHK", "total_sqft": "100Sq. Meter", "bath": 2, "price": 60.0},  # non-sqft
            {"location": None, "size": "2 BHK", "total_sqft": "1100", "bath": 2, "price": 65.0},  # missing location
        ]
    )
    clean_df, summary = clean_house_data(raw)
    assert len(clean_df) == 1
    assert summary["initial_rows"] == 6
    assert summary["final_rows"] == 1
    assert summary["total_removed"] == 5
