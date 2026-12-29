"""API tests using FastAPI TestClient."""

from fastapi.testclient import TestClient
from app.main import app


def test_health_and_metadata_endpoints():
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        assert health_resp.json()["model_loaded"] is True

        areas_resp = client.get("/areas")
        assert areas_resp.status_code == 200
        areas_data = areas_resp.json()
        assert areas_data["count"] > 50
        assert "Whitefield" in areas_data["areas"]

        insights_resp = client.get("/insights")
        assert insights_resp.status_code == 200
        assert insights_resp.json()["summary"]["total_listings"] > 10000

        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        assert "test_range_coverage_pct" in metrics_resp.json()


def test_check_price_valid_and_invalid_inputs():
    with TestClient(app) as client:
        valid_resp = client.post(
            "/check-price",
            json={
                "area": "Whitefield",
                "sqft": 1350,
                "bhk": 2,
                "bathrooms": 2,
                "asking_price": 85,
            },
        )
        assert valid_resp.status_code == 200
        data = valid_resp.json()
        assert data["verdict"] in ("Below range", "Within range", "Above range")
        assert len(data["similar_listings"]) == 5

        other_resp = client.post(
            "/check-price",
            json={
                "area": "Some Rare Colony",
                "sqft": 1350,
                "bhk": 2,
                "bathrooms": 2,
                "asking_price": 85,
            },
        )
        assert other_resp.status_code == 200
        assert other_resp.json()["low_confidence"] is True
        assert other_resp.json()["verdict"] is None

        invalid_sqft = client.post(
            "/check-price",
            json={
                "area": "Whitefield",
                "sqft": -100,
                "bhk": 2,
                "bathrooms": 2,
                "asking_price": 85,
            },
        )
        assert invalid_sqft.status_code == 422

        too_small_per_bhk = client.post(
            "/check-price",
            json={
                "area": "Whitefield",
                "sqft": 200,
                "bhk": 3,
                "bathrooms": 2,
                "asking_price": 35,
            },
        )
        assert too_small_per_bhk.status_code == 400
