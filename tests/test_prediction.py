import json
from pathlib import Path

import pandas as pd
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


class FakeBundledClassifier:
    def __init__(self, probabilities=(0.1, 0.7, 0.2)):
        self.probabilities = probabilities

    def predict(self, texts):
        return [
            [0 for _ in self.probabilities]
            for _ in texts
        ]

    def predict_proba(self, texts):
        return [
            [float(probability) for probability in self.probabilities]
            for _ in texts
        ]


BUNDLED_LABELS = ["Art. 63", "Art. 426", "Art. 147"]

BUNDLED_ARTICLES = {
    "Art. 426": {
        "titre_section": "Contrefaçon",
        "categorie_infraction": "Contrefaçon d'œuvre de l'esprit",
        "texte_loi": "Est un délit de contrefaçon toute reproduction.",
        "peine_principale": "3 mois à 2 ans d'emprisonnement",
        "amende": "160 000 Ariary à 6 000 000 Ariary",
        "type_sanction": "Délit",
    }
}


def make_bundled_artifact(probabilities=(0.1, 0.7, 0.2)):
    return {
        "clf": FakeBundledClassifier(probabilities),
        "labels": list(BUNDLED_LABELS),
        "articles": dict(BUNDLED_ARTICLES),
    }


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
        "TRAINING_MODEL_PATH",
        tmp_path / "training_model.pkl",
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


def test_real_model_smoke_loads_and_predicts():
    """Smoke test sur le vrai modèle et le vrai mapping livrés."""
    service = PredictionService()

    service.load_model()

    assert service.is_ready()
    assert service.mapping
    assert set(service.mapping) == set(service.labels)

    result = service.predict(
        "Il a reproduit un livre sans l'autorisation de l'auteur."
    )

    assert result["predicted_category"] == "Contrefaçon d'œuvre de l'esprit"
    assert result["confidence"] > 0.5
    assert result["legal_references"]
    reference = result["legal_references"][0]
    assert reference["article_id"] == "Art. 426"
    assert reference.get("texte_loi", "").strip()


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


@pytest.fixture
def bundled_service(tmp_path, monkeypatch):
    model_path = tmp_path / "model.pkl"
    model_path.write_bytes(b"fake model")
    mapping_path = tmp_path / "label_mapping.json"
    mapping_path.write_text("{}", encoding="utf-8")
    artifact = make_bundled_artifact()

    monkeypatch.setattr(prediction_service_module, "MODEL_PATH", model_path)
    monkeypatch.setattr(
        prediction_service_module,
        "TRAINING_MODEL_PATH",
        tmp_path / "training_model.pkl",
    )
    monkeypatch.setattr(
        prediction_service_module, "MAPPING_PATH", mapping_path
    )
    monkeypatch.setattr(
        prediction_service_module.joblib,
        "load",
        lambda path: artifact,
    )

    service = PredictionService()
    return service, artifact, mapping_path


def test_load_model_accepts_bundled_format(bundled_service):
    service, artifact, _ = bundled_service

    service.load_model()

    assert service.is_ready()
    assert service.model is artifact["clf"]
    assert service.labels == BUNDLED_LABELS
    assert service.articles == BUNDLED_ARTICLES


def test_load_model_falls_back_to_training_model_path(
    tmp_path, monkeypatch
):
    model_path = tmp_path / "model.pkl"
    training_model_path = tmp_path / "training_model.pkl"
    mapping_path = tmp_path / "label_mapping.json"
    training_model_path.write_bytes(b"fake model")
    mapping_path.write_text("{}", encoding="utf-8")
    loaded_paths = []

    def load_model(path):
        loaded_paths.append(path)
        return FakeModel()

    monkeypatch.setattr(prediction_service_module, "MODEL_PATH", model_path)
    monkeypatch.setattr(
        prediction_service_module,
        "TRAINING_MODEL_PATH",
        training_model_path,
    )
    monkeypatch.setattr(
        prediction_service_module, "MAPPING_PATH", mapping_path
    )
    monkeypatch.setattr(prediction_service_module.joblib, "load", load_model)

    service = PredictionService()
    service.load_model()

    assert service.is_ready()
    assert loaded_paths == [training_model_path]


def test_predict_bundled_uses_top_label_and_embedded_article(
    bundled_service,
):
    service, _, _ = bundled_service
    service.load_model()

    result = service.predict("Une description juridique de test.")

    assert result["predicted_category"] == (
        "Contrefaçon d'œuvre de l'esprit"
    )
    assert result["confidence"] == pytest.approx(0.7)
    assert result["legal_references"] == [
        {"article_id": "Art. 426", **BUNDLED_ARTICLES["Art. 426"]}
    ]
    assert "avis juridique" in result["disclaimer"]


def test_predict_bundled_supports_dataframe_articles(bundled_service):
    service, artifact, _ = bundled_service
    artifact["articles"] = pd.DataFrame(
        [
            {
                "categorie_infraction": "Contrefaçon d'œuvre de l'esprit",
                "texte_loi": "Extrait officiel de test.",
            }
        ],
        index=pd.Index(["Art. 426"], name="article_id"),
    )
    service.load_model()

    result = service.predict("Une description juridique de test.")

    assert result["predicted_category"] == (
        "Contrefaçon d'œuvre de l'esprit"
    )
    assert result["legal_references"] == [
        {
            "article_id": "Art. 426",
            "categorie_infraction": "Contrefaçon d'œuvre de l'esprit",
            "texte_loi": "Extrait officiel de test.",
        }
    ]


def test_predict_bundled_prefers_mapping_references(bundled_service):
    service, _, mapping_path = bundled_service
    mapping = {
        "Art. 426": {
            "articles": [
                {
                    "law": "Code pénal",
                    "article": "Art. 426",
                    "source": "https://example.test/officiel",
                }
            ]
        }
    }
    mapping_path.write_text(json.dumps(mapping), encoding="utf-8")
    service.load_model()

    result = service.predict("Une description juridique de test.")

    assert result["legal_references"] == mapping["Art. 426"]["articles"]


def test_predict_bundled_rejects_probability_label_mismatch(
    bundled_service, monkeypatch
):
    service, _, _ = bundled_service
    monkeypatch.setattr(
        prediction_service_module.joblib,
        "load",
        lambda path: {
            "clf": FakeBundledClassifier(probabilities=(0.2, 0.8)),
            "labels": ["Art. 63", "Art. 426", "Art. 147"],
            "articles": BUNDLED_ARTICLES,
        },
    )
    service.load_model()

    with pytest.raises(ValueError, match="incohérent"):
        service.predict("Une description juridique de test.")


@pytest.mark.parametrize(
    "artifact, expected_message",
    [
        ({"labels": ["Art. 63"], "articles": {}}, "'clf'"),
        ({"clf": FakeModel(), "articles": {}}, "labels"),
        (
            {"clf": FakeModel(), "labels": [], "articles": {}},
            "vide",
        ),
        (
            {
                "clf": FakeModel(),
                "labels": ["Art. 63", "Art. 63"],
                "articles": {},
            },
            "uniques",
        ),
        (
            {
                "clf": FakeModel(),
                "labels": ["Art. 63"],
                "articles": [],
            },
            "articles",
        ),
    ],
)
def test_load_model_rejects_invalid_bundled_artifact(
    configured_service, monkeypatch, artifact, expected_message
):
    service, _, _ = configured_service
    monkeypatch.setattr(
        prediction_service_module.joblib,
        "load",
        lambda path: artifact,
    )

    with pytest.raises(ValueError, match=expected_message):
        service.load_model()


def test_predict_bundled_converts_nan_values_to_none(bundled_service):
    service, artifact, _ = bundled_service
    artifact["articles"] = {
        "Art. 426": {
            "categorie_infraction": "Contrefaçon d'œuvre de l'esprit",
            "texte_loi": "Extrait de test.",
            "amende": float("nan"),
        }
    }
    service.load_model()

    result = service.predict("Une description juridique de test.")

    assert result["legal_references"][0]["amende"] is None


def test_label_mapping_is_aligned_with_corpus_labels():
    project_root = Path(__file__).resolve().parents[1]
    mapping_path = project_root / "models" / "label_mapping.json"
    cases_path = (
        project_root
        / "models"
        / "Training"
        / "data"
        / "raw"
        / "cas.csv"
    )

    mapping = json.loads(mapping_path.read_text(encoding="utf-8"))
    cases = pd.read_csv(cases_path, dtype=str, keep_default_na=False)
    expected_labels = set(cases["articles"])

    assert set(mapping) == expected_labels
    assert "à compléter" not in json.dumps(mapping, ensure_ascii=False)

    for label, info in mapping.items():
        references = info["articles"]
        assert references
        reference = references[0]
        assert reference["article_id"] == label
        assert reference["texte_loi"].strip()
        assert reference["categorie_infraction"].strip()
        assert reference["amende"] not in {"", "nan", "NaN", "None"}
