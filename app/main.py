import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.services.prediction_service import prediction_service


logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        prediction_service.load_model()
    except Exception:
        logger.exception(
            "Impossible de charger le modèle ML. "
            "L'API démarre en mode dégradé."
        )
    yield


app = FastAPI(
    title="MadaLaw AI",
    description="API de recherche et de prédiction juridique.",
    version="1.0.0",
    lifespan=lifespan
)

app.include_router(router, prefix="/api/v1")