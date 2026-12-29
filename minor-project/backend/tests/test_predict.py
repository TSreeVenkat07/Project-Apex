"""Unit tests for LocationGrouper and check_house_price."""

import pandas as pd
from src.predict import check_house_price, load_model_artifact
from src.transformers import LocationGrouper


def test_location_grouper_threshold():
    df = pd.DataFrame({"location": ["A"] * 10 + ["B"] * 9 + ["C"] * 2})
    grouper = LocationGrouper(min_count=10).fit(df)
    transformed = grouper.transform(pd.DataFrame({"location": ["A", "B", "Unknown"]}))
    assert transformed.ravel().tolist() == ["A", "other", "other"]


def test_check_house_price_verdicts_and_other_low_confidence():
    artifact = load_model_artifact()
    area = artifact["frequent_locations"][0]

    base = check_house_price(
        artifact=artifact,
        area=area,
        sqft=1400,
        bhk=3,
        bathrooms=2,
        asking_price=100.0,
    )
    assert base["low_confidence"] is False
    assert len(base["similar_listings"]) == 5
    assert len(base["explanations"]) >= 4

    below = check_house_price(
        artifact=artifact,
        area=area,
        sqft=1400,
        bhk=3,
        bathrooms=2,
        asking_price=max(1.0, base["range_low_lakhs"] - 10.0),
    )
    if base["range_low_lakhs"] > 10.0:
        assert below["verdict"] == "Below range"

    within = check_house_price(
        artifact=artifact,
        area=area,
        sqft=1400,
        bhk=3,
        bathrooms=2,
        asking_price=base["predicted_price_lakhs"],
    )
    assert within["verdict"] == "Within range"

    above = check_house_price(
        artifact=artifact,
        area=area,
        sqft=1400,
        bhk=3,
        bathrooms=2,
        asking_price=base["range_high_lakhs"] + 25.0,
    )
    assert above["verdict"] == "Above range"

    other_res = check_house_price(
        artifact=artifact,
        area="other",
        sqft=1400,
        bhk=3,
        bathrooms=2,
        asking_price=100.0,
    )
    assert other_res["low_confidence"] is True
    assert other_res["verdict"] is None
