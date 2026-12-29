from fastapi.testclient import TestClient
import gradio as gr
import pytest
import requests

import interfacegradio.app as webui
from app.main import app


def test_root_serves_gradio_interface_and_api_stays_available():
    client = TestClient(app)

    root = client.get("/")
    health = client.get("/api/v1/health")

    assert root.status_code == 200
    assert "text/html" in root.headers["content-type"]
    assert "MadaLaw AI" in root.text
    assert health.status_code == 200
    assert health.json()["service"] == "MadaLaw AI"


def test_format_result_uses_bundled_article_references():
    result = {
        "predicted_category": "Contrefaçon d'œuvre de l'esprit",
        "confidence": 0.9317,
        "legal_references": [
            {
                "article_id": "Art. 426",
                "titre_section": "Crimes et délits contre les propriétés",
                "categorie_infraction": "Contrefaçon d'œuvre de l'esprit",
                "texte_loi": "Est un délit de contrefaçon...",
                "peine_principale": "3 mois à 2 ans d'emprisonnement",
                "amende": "160 000 Ariary à 6 000 000 Ariary",
                "type_sanction": "Délit",
            }
        ],
        "disclaimer": "Résultat indicatif.",
    }

    categorie, confiance, refs_md, disclaimer = webui._format_result(result)

    assert categorie == "Contrefaçon d'œuvre de l'esprit"
    assert confiance == "93 %"
    assert "Art. 426" in refs_md
    assert "Est un délit de contrefaçon..." in refs_md
    assert "160 000 Ariary" in refs_md
    assert disclaimer == "Résultat indicatif."


def test_analyser_calls_prediction_api(monkeypatch):
    captured = {}

    class FakeResponse:
        status_code = 200

        def json(self):
            return {
                "predicted_category": "Contrefaçon d'œuvre de l'esprit",
                "confidence": 0.9,
                "legal_references": [{"article_id": "Art. 426"}],
                "disclaimer": "Résultat indicatif.",
            }

    def fake_post(url, json, timeout):
        captured.update(url=url, json=json, timeout=timeout)
        return FakeResponse()

    monkeypatch.setattr(webui.requests, "post", fake_post)

    categorie, confiance, refs_md, disclaimer, dropdown, history = (
        webui.analyser(
            "Un homme a diffusé une œuvre sans autorisation de son auteur.",
            [],
        )
    )

    assert captured["url"] == webui.API_URL
    assert captured["json"]["description"].startswith("Un homme")
    assert captured["timeout"] == 30
    assert categorie == "Contrefaçon d'œuvre de l'esprit"
    assert confiance == "90 %"
    assert "Art. 426" in refs_md
    assert disclaimer == "Résultat indicatif."
    assert len(history) == 1
    assert history[0]["result"]["description"].startswith("Un homme")
    assert dropdown["value"] == history[0]["value"]


def test_analyser_handles_unavailable_model(monkeypatch):
    class FakeResponse:
        status_code = 503

    monkeypatch.setattr(
        webui.requests,
        "post",
        lambda url, json, timeout: FakeResponse(),
    )

    with pytest.raises(gr.Error, match="modèle n'est pas disponible"):
        webui.analyser(
            "Une description suffisamment longue pour déclencher l'analyse.",
            [],
        )


def test_analyser_handles_network_error(monkeypatch):
    def fake_post(url, json, timeout):
        raise requests.ConnectionError("service indisponible")

    monkeypatch.setattr(webui.requests, "post", fake_post)

    with pytest.raises(gr.Error, match="Impossible de contacter"):
        webui.analyser(
            "Une description suffisamment longue pour déclencher l'analyse.",
            [],
        )
