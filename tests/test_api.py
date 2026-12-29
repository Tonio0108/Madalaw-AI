
from fastapi.testclient import TestClient
from app.main import app
from app.services.prediction_service import prediction_service

client = TestClient(app)


def test_health():
    response = client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["service"] == "MadaLaw AI"


def test_prediction_validation():
    response = client.post(
        "/api/v1/predict",
        json={"description": "Court"}
    )

    assert response.status_code == 422


def test_prediction_without_model():
    response = client.post(
        "/api/v1/predict",
        json={
            "description": (
                "Une personne est accusée d'avoir "
                "pris le téléphone d'une autre personne."
            )
        }
    )

    assert response.status_code == 503


def test_prediction_internal_error_is_logged(monkeypatch, caplog):
    def raise_error(description):
        raise RuntimeError("Erreur interne simulée")

    monkeypatch.setattr(prediction_service, "predict", raise_error)

    with caplog.at_level("ERROR"):
        response = client.post(
            "/api/v1/predict",
            json={
                "description": (
                    "Une description suffisamment longue "
                    "pour déclencher la prédiction."
                )
            },
        )

    assert response.status_code == 500
    assert response.json()["detail"] == (
        "Une erreur est survenue pendant la prédiction."
    )
    assert "Erreur pendant la prédiction" in caplog.text


def test_health_degrades_when_model_loading_fails(monkeypatch):
    def raise_loading_error():
        raise ValueError("Modèle corrompu")

    monkeypatch.setattr(prediction_service, "load_model", raise_loading_error)
    monkeypatch.setattr(prediction_service, "model", None)

    with TestClient(app) as degraded_client:
        response = degraded_client.get("/api/v1/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["model_ready"] is False
