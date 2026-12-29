from fastapi import APIRouter, HTTPException

from app.schemas.prediction import (
    PredictionRequest,
    PredictionResponse
)

from app.services.prediction_service import prediction_service


router = APIRouter()


@router.get("/health")
def health():
    return {
        "status": "ok",
        "service": "MadaLaw AI"
    }


@router.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(request: PredictionRequest):

    try:
        result = prediction_service.predict(
            request.description
        )

        return result

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=str(error)
        )