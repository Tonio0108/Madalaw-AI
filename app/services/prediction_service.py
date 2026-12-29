
import json
import logging
from pathlib import Path

import joblib


logger = logging.getLogger(__name__)

# Racine du projet MadaLaw AI
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"
MAPPING_PATH = PROJECT_ROOT / "models" / "label_mapping.json"


class ModelUnavailableError(Exception):
    """Exception levée lorsque le modèle ML n'est pas disponible."""


class PredictionService:

    def __init__(self):
        self.model = None
        self.mapping = {}

    def load_model(self):
        """Charge le modèle ML et le mapping juridique."""

        if not MODEL_PATH.exists():
            raise FileNotFoundError("Fichier model.pkl introuvable.")

        if not MAPPING_PATH.exists():
            raise FileNotFoundError("Fichier label_mapping.json introuvable.")

        try:
            model = joblib.load(MODEL_PATH)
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

        if not hasattr(model, "predict"):
            raise ValueError("Le modèle doit posséder une méthode predict().")

        if not hasattr(model, "predict_proba"):
            raise ValueError(
                "Le modèle doit posséder une méthode predict_proba()."
            )

        self._validate_mapping(mapping)

        self.model = model
        self.mapping = mapping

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

        try:
            prediction = self.model.predict([description])[0]
            probabilities = self.model.predict_proba([description])[0]
        except Exception as error:
            logger.exception("Erreur pendant l'exécution du modèle ML.")
            raise RuntimeError(
                "Erreur pendant l'exécution du modèle ML."
            ) from error

        if len(probabilities) == 0:
            raise ValueError(
                "Le modèle n'a retourné aucune probabilité."
            )

        confidence = float(max(probabilities))
        category = str(prediction)

        legal_info = self.mapping.get(category, {})

        return {
            "description": description,
            "predicted_category": category,
            "confidence": confidence,
            "legal_references": legal_info.get("articles", []),
            "disclaimer": (
                "Résultat indicatif, ne constituant pas un avis juridique. "
                "Vérifiez les références dans les textes officiels en vigueur."
            )
        }


prediction_service = PredictionService()
