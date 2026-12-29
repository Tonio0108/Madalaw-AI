import json
import logging
import math
from pathlib import Path

import joblib


logger = logging.getLogger(__name__)

# Racine du projet MadaLaw AI
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"
TRAINING_MODEL_PATH = (
    PROJECT_ROOT / "models" / "Training" / "model.pkl"
)
MAPPING_PATH = PROJECT_ROOT / "models" / "label_mapping.json"

DISCLAIMER = (
    "Résultat indicatif, ne constituant pas un avis juridique. "
    "Vérifiez les références dans les textes officiels en vigueur."
)


class ModelUnavailableError(Exception):
    """Exception levée lorsque le modèle ML n'est pas disponible."""


class PredictionService:

    def __init__(self):
        self.model = None
        self.labels = None
        self.articles = None
        self.mapping = {}

    def load_model(self):
        """Charge le modèle ML et le mapping juridique."""

        model_path = MODEL_PATH
        if not model_path.exists():
            model_path = TRAINING_MODEL_PATH

        if not model_path.exists():
            raise FileNotFoundError("Fichier model.pkl introuvable.")

        if not MAPPING_PATH.exists():
            raise FileNotFoundError("Fichier label_mapping.json introuvable.")

        try:
            artifact = joblib.load(model_path)
        except Exception as error:
            raise ValueError(
                "Impossible de charger le fichier model.pkl."
            ) from error

        try:
            with open(MAPPING_PATH, "r", encoding="utf-8") as file:
                mapping = json.load(file)
        except (OSError, json.JSONDecodeError) as error:
            raise ValueError(
                "Impossible de charger le fichier label_mapping.json."
            ) from error

        model, labels, articles = self._unpack_artifact(artifact)
        self._validate_predictor(model)
        self._validate_mapping(mapping)

        self.model = model
        self.labels = labels
        self.articles = articles
        self.mapping = mapping

        logger.info("Modèle ML chargé depuis %s.", model_path)

    @staticmethod
    def _unpack_artifact(artifact):
        """Extrait le prédicteur, les labels et les articles du modèle."""
        if not isinstance(artifact, dict):
            return artifact, None, None

        if "clf" not in artifact:
            raise ValueError(
                "Le modèle livré doit contenir la clé 'clf'."
            )

        model = artifact["clf"]
        labels = artifact.get("labels")

        if labels is None or isinstance(labels, (str, bytes)):
            raise ValueError(
                "Le modèle livré doit contenir une liste de labels."
            )

        try:
            labels = [str(label) for label in labels]
        except TypeError as error:
            raise ValueError(
                "Les labels du modèle doivent être itérables."
            ) from error

        if not labels:
            raise ValueError("La liste des labels du modèle est vide.")

        if len(set(labels)) != len(labels):
            raise ValueError("Les labels du modèle doivent être uniques.")

        articles = artifact.get("articles")
        if (
            articles is not None
            and not isinstance(articles, dict)
            and not (
                hasattr(articles, "index") and hasattr(articles, "loc")
            )
        ):
            raise ValueError(
                "Le champ 'articles' doit être un DataFrame "
                "ou un dictionnaire."
            )

        return model, labels, articles

    @staticmethod
    def _validate_predictor(model):
        if not hasattr(model, "predict"):
            raise ValueError("Le modèle doit posséder une méthode predict().")

        if not hasattr(model, "predict_proba"):
            raise ValueError(
                "Le modèle doit posséder une méthode predict_proba()."
            )

    @staticmethod
    def _validate_mapping(mapping):
        """Valide la structure du mapping juridique."""
        if not isinstance(mapping, dict):
            raise ValueError(
                "Le mapping juridique doit être un objet JSON."
            )

        for category, info in mapping.items():
            if not isinstance(category, str) or not category.strip():
                raise ValueError(
                    "Chaque catégorie du mapping doit être une chaîne non vide."
                )

            if not isinstance(info, dict):
                raise ValueError(
                    f"Le mapping de la catégorie '{category}' "
                    "doit être un objet."
                )

            articles = info.get("articles")
            if not isinstance(articles, list):
                raise ValueError(
                    f"Le champ 'articles' de la catégorie '{category}' "
                    "doit être une liste."
                )

            if not all(isinstance(article, dict) for article in articles):
                raise ValueError(
                    f"Les articles de la catégorie '{category}' "
                    "doivent être des objets."
                )

    def is_ready(self):
        """Indique si le modèle est chargé."""
        return self.model is not None

    def predict(self, description: str):
        """Effectue une prédiction juridique."""

        if not self.is_ready():
            raise ModelUnavailableError(
                "Le modèle ML n'est pas encore disponible."
            )

        if self.labels is not None:
            return self._predict_bundled(description)

        return self._predict_direct(description)

    def _predict_direct(self, description: str):
        try:
            prediction = self.model.predict([description])[0]
            raw_probabilities = self.model.predict_proba([description])[0]
        except Exception as error:
            logger.exception("Erreur pendant l'exécution du modèle ML.")
            raise RuntimeError(
                "Erreur pendant l'exécution du modèle ML."
            ) from error

        probabilities = self._normalize_probabilities(raw_probabilities)
        confidence = max(probabilities)
        category = str(prediction)
        references = self._resolve_mapping(category)

        return self._build_response(
            description,
            category,
            confidence,
            references or [],
        )

    def _predict_bundled(self, description: str):
        try:
            batch_probabilities = self.model.predict_proba([description])
            raw_probabilities = batch_probabilities[0]
        except Exception as error:
            logger.exception("Erreur pendant l'exécution du modèle ML.")
            raise RuntimeError(
                "Erreur pendant l'exécution du modèle ML."
            ) from error

        probabilities = self._normalize_probabilities(raw_probabilities)

        if len(probabilities) != len(self.labels):
            raise ValueError(
                "Le nombre de probabilités retournées est incohérent "
                "avec les labels du modèle."
            )

        best_index = max(
            range(len(probabilities)),
            key=probabilities.__getitem__,
        )
        label = self.labels[best_index]
        confidence = probabilities[best_index]
        article = self._get_article(label)

        category = label
        if article is not None:
            raw_category = article.get("categorie_infraction")
            if isinstance(raw_category, str) and raw_category.strip():
                category = raw_category.strip()

        references = self._resolve_mapping(label, category)
        if references is None and article is not None:
            references = [article]

        return self._build_response(
            description,
            category,
            confidence,
            references or [],
        )

    @staticmethod
    def _normalize_probabilities(probabilities):
        try:
            values = [float(probability) for probability in probabilities]
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Le modèle a retourné des probabilités invalides."
            ) from error

        if not values:
            raise ValueError(
                "Le modèle n'a retourné aucune probabilité."
            )

        if any(
            not math.isfinite(value) or value < 0 or value > 1
            for value in values
        ):
            raise ValueError(
                "Le modèle a retourné des probabilités invalides."
            )

        return values

    @staticmethod
    def _to_builtin(value):
        if hasattr(value, "item"):
            try:
                value = value.item()
            except (AttributeError, ValueError):
                pass
        if isinstance(value, float) and not math.isfinite(value):
            return None
        return value

    def _get_article(self, label):
        if self.articles is None:
            return None

        try:
            if isinstance(self.articles, dict):
                article = self.articles.get(label)
            elif label in self.articles.index:
                article = self.articles.loc[label].to_dict()
            else:
                article = None
        except (AttributeError, KeyError, TypeError):
            logger.warning("Article introuvable pour le label %s.", label)
            return None

        if not isinstance(article, dict):
            return None

        reference = {"article_id": label}
        for key, value in article.items():
            reference[str(key)] = self._to_builtin(value)
        reference["article_id"] = label

        return reference

    def _resolve_mapping(self, *keys):
        for key in keys:
            if key is None:
                continue
            info = self.mapping.get(key)
            if isinstance(info, dict):
                articles = info.get("articles")
                if isinstance(articles, list) and articles:
                    return articles
        return None

    @staticmethod
    def _build_response(description, category, confidence, references):
        return {
            "description": description,
            "predicted_category": category,
            "confidence": confidence,
            "legal_references": references,
            "disclaimer": DISCLAIMER,
        }


prediction_service = PredictionService()
