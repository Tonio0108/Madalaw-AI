import json

import pytest

import app.services.prediction_service as prediction_service_module
from app.services.prediction_service import (
    ModelUnavailableError,
    PredictionService,
)


MAPPING = {
    "vol": {
        "articles": [
            {
                "law": "Code pénal",
                "article": "Article de test",
                "source": "https://example.test/officiel",
            }
        ]
    },
    "escroquerie": {
        "articles": [
            {
                "law": "Code pénal",
                "article": "Article de test 2",
                "source": "https://example.test/officiel-2",
            }
        ]
    },
}


class FakeModel:
    """Faux modèle utilisé uniquement pour les tests."""

    def __init__(self, category="vol", probabilities=(0.1, 0.9)):
        self.category = category
        self.probabilities = probabilities

    def predict(self, texts):
        return [self.category for _ in texts]

    def predict_proba(self, texts):
        return [self.probabilities for _ in texts]


class ModelWithoutPredictProba:
    def predict(self, texts):
        return ["vol" for _ in texts]


class ModelWithoutPredict:
    def predict_proba(self, texts):
        return [[0.1, 0.9] for _ in texts]


class BrokenModel:
    def predict(self, texts):
        raise RuntimeError("Erreur simulée du modèle")

    def predict_proba(self, texts):
        raise RuntimeError("Erreur simulée du modèle")


class ModelWithEmptyProbabilities:
    def predict(self, texts):
        return ["vol" for _ in texts]

    def predict_proba(self, texts):
        return [[] for _ in texts]


@pytest.fixture
def configured_service(tmp_path, monkeypatch):
    model_path = tmp_path / "model.pkl"
    model_path.write_bytes(b"fake model")
    mapping_path = tmp_path / "label_mapping.json"
    mapping_path.write_text(json.dumps(MAPPING), encoding="utf-8")

    monkeypatch.setattr(prediction_service_module, "MODEL_PATH", model_path)
    monkeypatch.setattr(
        prediction_service_module, "MAPPING_PATH", mapping_path
    )
    monkeypatch.setattr(
        prediction_service_module.joblib,
        "load",
        lambda path: FakeModel(),
    )

    service = PredictionService()
    return service, model_path, mapping_path


def test_load_model_missing_file(tmp_path, monkeypatch):
    monkeypatch.setattr(
        prediction_service_module, "MODEL_PATH", tmp_path / "absent.pkl"
    )
    monkeypatch.setattr(
        prediction_service_module,
        "MAPPING_PATH",
        tmp_path / "label_mapping.json",
    )

    service = PredictionService()

    with pytest.raises(FileNotFoundError):
        service.load_model()


def test_load_model_missing_mapping(tmp_path, monkeypatch):
    model_path = tmp_path / "model.pkl"
    model_path.write_bytes(b"fake model")

    monkeypatch.setattr(prediction_service_module, "MODEL_PATH", model_path)
    monkeypatch.setattr(
        prediction_service_module,
        "MAPPING_PATH",
        tmp_path / "absent.json",
    )

    service = PredictionService()

    with pytest.raises(FileNotFoundError):
        service.load_model()


def test_load_model_rejects_model_without_predict_proba(
    configured_service, monkeypatch
):
    service, _, _ = configured_service
    monkeypatch.setattr(
        prediction_service_module.joblib,
        "load",
        lambda path: ModelWithoutPredictProba(),
    )

    with pytest.raises(ValueError, match="predict_proba"):
        service.load_model()


def test_load_model_loads_model_and_mapping(configured_service):
    service, _, _ = configured_service

    service.load_model()

    assert service.is_ready()
    assert service.mapping == MAPPING


def test_predict_returns_expected_response(configured_service):
    service, _, _ = configured_service
    service.load_model()

    result = service.predict("Une personne a pris le téléphone d'autrui.")

    assert result["description"] == (
        "Une personne a pris le téléphone d'autrui."
    )
    assert result["predicted_category"] == "vol"
    assert result["confidence"] == pytest.approx(0.9)
    assert result["legal_references"] == MAPPING["vol"]["articles"]
    assert "avis juridique" in result["disclaimer"]


def test_predict_unknown_category_returns_empty_references(
    configured_service, monkeypatch
):
    service, _, _ = configured_service
    monkeypatch.setattr(
        prediction_service_module.joblib,
        "load",
        lambda path: FakeModel(category="categorie_inconnue"),
    )
    service.load_model()

    result = service.predict("Une situation sans correspondance connue.")

    assert result["predicted_category"] == "categorie_inconnue"
    assert result["legal_references"] == []


def test_predict_without_loaded_model_raises():
    service = PredictionService()

    with pytest.raises(ModelUnavailableError):
        service.predict("Une description suffisamment longue pour être valide.")


def test_load_model_rejects_unreadable_model_file(
    configured_service, monkeypatch
):
    service, _, _ = configured_service

    def raise_load_error(path):
        raise RuntimeError("fichier illisible")

    monkeypatch.setattr(
        prediction_service_module.joblib,
        "load",
        raise_load_error,
    )

    with pytest.raises(ValueError, match="model.pkl"):
        service.load_model()


def test_load_model_rejects_invalid_mapping_json(configured_service):
    service, _, mapping_path = configured_service
    mapping_path.write_text("{invalide", encoding="utf-8")

    with pytest.raises(ValueError, match="label_mapping.json"):
        service.load_model()


@pytest.mark.parametrize(
    "invalid_mapping, expected_message",
    [
        ([], "objet JSON"),
        ({"vol": []}, "doit être un objet"),
        ({"vol": {"articles": "pas une liste"}}, "'articles'"),
        ({"vol": {"articles": ["pas un objet"]}}, "doivent être des objets"),
    ],
)
def test_load_model_rejects_invalid_mapping_structure(
    configured_service,
    invalid_mapping,
    expected_message,
):
    service, _, mapping_path = configured_service
    mapping_path.write_text(
        json.dumps(invalid_mapping),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match=expected_message):
        service.load_model()


def test_load_model_rejects_model_without_predict(
    configured_service, monkeypatch
):
    service, _, _ = configured_service
    monkeypatch.setattr(
        prediction_service_module.joblib,
        "load",
        lambda path: ModelWithoutPredict(),
    )

    with pytest.raises(ValueError, match="predict"):
        service.load_model()


def test_predict_wraps_model_execution_error(
    configured_service, monkeypatch
):
    service, _, _ = configured_service
    monkeypatch.setattr(
        prediction_service_module.joblib,
        "load",
        lambda path: BrokenModel(),
    )
    service.load_model()

    with pytest.raises(RuntimeError, match="modèle ML"):
        service.predict("Une description suffisamment longue pour être valide.")


def test_predict_rejects_empty_probabilities(configured_service, monkeypatch):
    service, _, _ = configured_service
    monkeypatch.setattr(
        prediction_service_module.joblib,
        "load",
        lambda path: ModelWithEmptyProbabilities(),
    )
    service.load_model()

    with pytest.raises(ValueError, match="aucune probabilité"):
        service.predict("Une description suffisamment longue pour être valide.")
