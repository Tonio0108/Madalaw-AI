from pydantic import BaseModel, Field


class PredictionRequest(BaseModel):
    description: str = Field(
        min_length=20,
        max_length=10000,
        description="Description du fait juridique"
    )


class PredictionResponse(BaseModel):
    description: str
    predicted_category: str
    confidence: float
    legal_references: list[dict]
    disclaimer: str