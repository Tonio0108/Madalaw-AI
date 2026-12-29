import json
import joblib

from pathlib import Path


MODEL_PATH = Path("models/model.pkl")
MAPPING_PATH = Path("models/label_mapping.json")


class PredictionService:

    def __init__(self):
        self.model = None
        self.mapping = {}

    def load_model(self):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                "Le modèle entraîné est introuvable."
            )

        if not MAPPING_PATH.exists():
            raise FileNotFoundError(
                "Le mapping juridique est introuvable."
            )

        self.model = joblib.load(MODEL_PATH)

        with open(MAPPING_PATH, "r", encoding="utf-8") as file:
            self.mapping = json.load(file)

    def predict(self, description: str):

        if self.model is None:
            raise RuntimeError("Le modèle n'est pas chargé.")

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
                "Cette prédiction est indicative. "
                "Les références juridiques doivent être vérifiées "
                "dans leur version officielle en vigueur."
            )
        }


prediction_service = PredictionService()