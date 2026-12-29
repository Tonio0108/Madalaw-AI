
import logging

from fastapi import APIRouter, HTTPException, status

from app.schemas.prediction import (
    PredictionRequest,
    PredictionResponse
)

from app.services.prediction_service import (
    prediction_service,
    ModelUnavailableError
)


logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/health")
def health():
    return {
        "status": "ok",
        "service": "MadaLaw AI",
        "model_ready": prediction_service.is_ready()
    }


@router.post(
    "/predict",
    response_model=PredictionResponse
)
def predict(request: PredictionRequest):

    try:
        return prediction_service.predict(request.description)

    except ModelUnavailableError as error:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(error)
        )

    except Exception:
        logger.exception("Erreur pendant la prédiction.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Une erreur est survenue pendant la prédiction."
        )
