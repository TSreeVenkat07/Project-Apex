"""Pydantic request and response schemas for the FairGhar API."""

from pydantic import BaseModel, Field, field_validator


class CheckPriceRequest(BaseModel):
    """Input payload for POST /check-price."""

    area: str = Field(..., min_length=1, max_length=120, description="Bengaluru locality name")
    sqft: float = Field(..., gt=0, le=100000, description="Total area in square feet")
    bhk: int = Field(..., ge=1, le=20, description="Number of bedrooms (BHK)")
    bathrooms: int = Field(..., ge=1, le=20, description="Number of bathrooms")
    asking_price: float = Field(..., gt=0, le=100000, description="Seller asking price in Lakhs")

    @field_validator("area")
    @classmethod
    def strip_area(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Area cannot be blank.")
        return cleaned


class CoefficientExplanation(BaseModel):
    """Single model coefficient contribution explanation."""

    factor: str
    input_value: str
    coefficient: float
    effect_description: str


class SimilarListing(BaseModel):
    """Comparable training listing."""

    location: str
    total_sqft: float
    bhk: int
    bath: int
    price_lakhs: float
    price_per_sqft: float


class CheckPriceResponse(BaseModel):
    """Response payload for POST /check-price."""

    area: str
    mapped_area: str
    sqft: float
    bhk: int
    bathrooms: int
    asking_price_lakhs: float
    predicted_price_lakhs: float
    range_low_lakhs: float
    range_high_lakhs: float
    difference_lakhs: float
    difference_pct: float
    verdict: str | None
    low_confidence: bool
    confidence_note: str
    model_name: str
    explanations: list[CoefficientExplanation]
    similar_listings: list[SimilarListing]
