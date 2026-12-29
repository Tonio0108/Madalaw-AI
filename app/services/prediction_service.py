
import json
import joblib
from pathlib import Path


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

        model = joblib.load(MODEL_PATH)

        with open(MAPPING_PATH, "r", encoding="utf-8") as file:
            mapping = json.load(file)

        if not hasattr(model, "predict"):
            raise ValueError("Le modèle doit posséder une méthode predict().")

        if not hasattr(model, "predict_proba"):
            raise ValueError(
                "Le modèle doit posséder une méthode predict_proba()."
            )

        self.model = model
        self.mapping = mapping

    def is_ready(self):
        """Indique si le modèle est chargé."""
        return self.model is not None

    def predict(self, description: str):
        """Effectue une prédiction juridique."""

        if not self.is_ready():
            raise ModelUnavailableError(
                "Le modèle ML n'est pas encore disponible."
            )

        prediction = self.model.predict([description])[0]
        probabilities = self.model.predict_proba([description])[0]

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
