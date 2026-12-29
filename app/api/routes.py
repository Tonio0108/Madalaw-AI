
import logging
from time import perf_counter

from fastapi import APIRouter, HTTPException, status

from app.schemas.prediction import (
    PredictionRequest,
    PredictionResponse
)

from app.services.monitoring_service import log_prediction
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

    started_at = perf_counter()
    try:
        result = prediction_service.predict(request.description)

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

    log_prediction(
        request.description,
        result,
        latency_ms=(perf_counter() - started_at) * 1000,
    )
    return result
