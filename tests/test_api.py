
from fastapi.testclient import TestClient
from app.main import app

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
