"""Prediction, fairness range verdict, coefficient explanation, and similar listings."""

from pathlib import Path
from typing import Any
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor

from src.train import PIPELINE_PATH


def load_model_artifact(path: Path = PIPELINE_PATH) -> dict[str, Any]:
    """Load the serialized model pipeline and metadata."""
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {path}. Run 'python -m src.train' first."
        )
    return joblib.load(path)


def _extract_coefficient_explanations(
    artifact: dict[str, Any],
    area: str,
    sqft: float,
    bhk: int,
    bathrooms: int,
) -> list[dict[str, Any]]:
    """Extract linear regression coefficients and human-readable explanations."""
    pipeline = artifact["pipeline"]
    is_log = bool(artifact.get("is_log_target", False))

    if isinstance(pipeline, TransformedTargetRegressor):
        reg_pipe = pipeline.regressor_
    else:
        reg_pipe = pipeline

    if "prep" not in reg_pipe.named_steps or "reg" not in reg_pipe.named_steps:
        return []

    prep = reg_pipe.named_steps["prep"]
    reg = reg_pipe.named_steps["reg"]
    if not hasattr(reg, "coef_"):
        return []

    feature_names = list(prep.get_feature_names_out())
    coefs = np.asarray(reg.coef_, dtype=float)
    coef_map = dict(zip(feature_names, coefs))
    intercept = float(reg.intercept_)

    explanations: list[dict[str, Any]] = []

    # Location coefficient
    mapped_area = area if area in artifact.get("frequent_locations", []) else "other"
    loc_key = f"loc__location_{mapped_area}"
    loc_coef = float(coef_map.get(loc_key, 0.0))

    if is_log:
        pct_effect = (np.exp(loc_coef) - 1.0) * 100.0
        explanations.append(
            {
                "factor": "Location",
                "input_value": mapped_area,
                "coefficient": round(loc_coef, 4),
                "effect_description": (
                    f"{mapped_area} shifts predicted price by {pct_effect:+.1f}% vs. reference location"
                    if loc_key in coef_map
                    else f"{mapped_area} is the reference location (0.0% baseline shift)"
                ),
            }
        )
        sqft_coef = float(coef_map.get("log_sqft__log_total_sqft", 0.0))
        explanations.append(
            {
                "factor": "Total Sqft (log)",
                "input_value": f"{sqft:.0f} sq ft",
                "coefficient": round(sqft_coef, 4),
                "effect_description": f"1% larger area changes predicted price by {sqft_coef:+.2f}%",
            }
        )
        bhk_coef = float(coef_map.get("num_other__bhk", 0.0))
        bhk_pct = (np.exp(bhk_coef) - 1.0) * 100.0
        explanations.append(
            {
                "factor": "BHK",
                "input_value": str(bhk),
                "coefficient": round(bhk_coef, 4),
                "effect_description": f"Each extra BHK shifts price by {bhk_pct:+.1f}% (holding sqft & bath fixed)",
            }
        )
        bath_coef = float(coef_map.get("num_other__bath", 0.0))
        bath_pct = (np.exp(bath_coef) - 1.0) * 100.0
        explanations.append(
            {
                "factor": "Bathrooms",
                "input_value": str(bathrooms),
                "coefficient": round(bath_coef, 4),
                "effect_description": f"Each extra bathroom shifts price by {bath_pct:+.1f}%",
            }
        )
    else:
        explanations.append(
            {
                "factor": "Location",
                "input_value": mapped_area,
                "coefficient": round(loc_coef, 4),
                "effect_description": (
                    f"{mapped_area} adds {loc_coef:+.2f} Lakhs vs. reference location"
                    if loc_key in coef_map
                    else f"{mapped_area} is the reference location (+0.00 Lakhs)"
                ),
            }
        )
        sqft_coef = float(coef_map.get("num__total_sqft", 0.0))
        explanations.append(
            {
                "factor": "Total Sqft",
                "input_value": f"{sqft:.0f} sq ft",
                "coefficient": round(sqft_coef, 4),
                "effect_description": f"Each extra sq ft changes price by {sqft_coef:+.3f} Lakhs ({sqft_coef * 100:+.1f} Lakhs per 100 sq ft)",
            }
        )
        bhk_coef = float(coef_map.get("num__bhk", 0.0))
        explanations.append(
            {
                "factor": "BHK",
                "input_value": str(bhk),
                "coefficient": round(bhk_coef, 4),
                "effect_description": f"Each extra BHK changes price by {bhk_coef:+.2f} Lakhs",
            }
        )
        bath_coef = float(coef_map.get("num__bath", 0.0))
        explanations.append(
            {
                "factor": "Bathrooms",
                "input_value": str(bathrooms),
                "coefficient": round(bath_coef, 4),
                "effect_description": f"Each extra bathroom changes price by {bath_coef:+.2f} Lakhs",
            }
        )

    explanations.append(
        {
            "factor": "Model Intercept",
            "input_value": "baseline",
            "coefficient": round(intercept, 4),
            "effect_description": (
                f"Base log-price intercept is {intercept:.3f}"
                if is_log
                else f"Base price intercept is {intercept:.2f} Lakhs"
            ),
        }
    )
    return explanations


def find_similar_listings(
    train_listings: pd.DataFrame,
    area: str,
    sqft: float,
    bhk: int,
    bathrooms: int,
    limit: int = 5,
) -> list[dict[str, Any]]:
    """Find up to `limit` most similar training listings by area, sqft, BHK, and bath."""
    df = train_listings.copy()
    same_area = df[df["location"].str.lower() == area.strip().lower()].copy()
    pool = same_area if len(same_area) >= limit else df

    pool["distance"] = (
        (pool["location"].str.lower() != area.strip().lower()).astype(float) * 2.0
        + np.abs(pool["total_sqft"] - sqft) / max(sqft, 1.0)
        + 0.35 * np.abs(pool["bhk"] - bhk)
        + 0.15 * np.abs(pool["bath"] - bathrooms)
    )
    top = pool.sort_values("distance", ascending=True).head(limit)

    results: list[dict[str, Any]] = []
    for _, row in top.iterrows():
        ppsf = (float(row["price"]) * 100000.0) / float(row["total_sqft"])
        results.append(
            {
                "location": str(row["location"]),
                "total_sqft": round(float(row["total_sqft"]), 1),
                "bhk": int(row["bhk"]),
                "bath": int(row["bath"]),
                "price_lakhs": round(float(row["price"]), 2),
                "price_per_sqft": round(ppsf, 0),
            }
        )
    return results


def check_house_price(
    artifact: dict[str, Any],
    area: str,
    sqft: float,
    bhk: int,
    bathrooms: int,
    asking_price: float,
) -> dict[str, Any]:
    """Predict fair price range, assign verdict, explain via coefficients, and fetch similar listings."""
    clean_area = area.strip()
    frequent_locations = set(artifact.get("frequent_locations", []))
    low_confidence = clean_area.lower() == "other" or clean_area not in frequent_locations

    input_df = pd.DataFrame(
        [
            {
                "location": clean_area,
                "total_sqft": float(sqft),
                "bhk": int(bhk),
                "bath": int(bathrooms),
            }
        ]
    )

    pipeline = artifact["pipeline"]
    predicted_price = float(pipeline.predict(input_df)[0])
    err_p10 = float(artifact["err_p10"])
    err_p90 = float(artifact["err_p90"])

    lower_bound = max(0.0, predicted_price + err_p10)
    upper_bound = max(lower_bound, predicted_price + err_p90)

    if low_confidence:
        verdict = None
        confidence_note = (
            f"Area '{clean_area}' has fewer than 10 training listings (mapped to 'other'). "
            "Confidence is low, so no fairness verdict is issued."
        )
    else:
        confidence_note = "Area has sufficient training data (>= 10 listings) for a calibrated range."
        if asking_price < lower_bound:
            verdict = "Below range"
        elif asking_price > upper_bound:
            verdict = "Above range"
        else:
            verdict = "Within range"

    diff_lakhs = asking_price - predicted_price
    diff_pct = (diff_lakhs / predicted_price * 100.0) if predicted_price > 0 else 0.0

    explanations = _extract_coefficient_explanations(
        artifact=artifact,
        area=clean_area,
        sqft=float(sqft),
        bhk=int(bhk),
        bathrooms=int(bathrooms),
    )
    similar = find_similar_listings(
        train_listings=artifact["train_listings"],
        area=clean_area,
        sqft=float(sqft),
        bhk=int(bhk),
        bathrooms=int(bathrooms),
        limit=5,
    )

    return {
        "area": clean_area,
        "mapped_area": clean_area if not low_confidence else "other",
        "sqft": float(sqft),
        "bhk": int(bhk),
        "bathrooms": int(bathrooms),
        "asking_price_lakhs": round(float(asking_price), 2),
        "predicted_price_lakhs": round(predicted_price, 2),
        "range_low_lakhs": round(lower_bound, 2),
        "range_high_lakhs": round(upper_bound, 2),
        "difference_lakhs": round(diff_lakhs, 2),
        "difference_pct": round(diff_pct, 1),
        "verdict": verdict,
        "low_confidence": low_confidence,
        "confidence_note": confidence_note,
        "model_name": artifact.get("model_name", "unknown"),
        "explanations": explanations,
        "similar_listings": similar,
    }
