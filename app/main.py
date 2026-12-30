import logging
from contextlib import asynccontextmanager

import gradio as gr
from fastapi import FastAPI
from gradio import mount_gradio_app

from app.api.monitoring_routes import (
    api_router as monitoring_api_router,
    page_router as monitoring_page_router,
)
from app.api.routes import router
from app.services.prediction_service import prediction_service
from interfacegradio.app import CSS as WEBUI_CSS
from interfacegradio.app import demo as webui_demo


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
app.include_router(monitoring_api_router, prefix="/api/v1")
app.include_router(monitoring_page_router)

app = mount_gradio_app(
    app,
    webui_demo,
    path="/",
    theme=gr.themes.Soft(),
    css=WEBUI_CSS,
    footer_links=["settings"],
)