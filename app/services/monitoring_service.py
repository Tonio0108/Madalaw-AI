import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path


logger = logging.getLogger(__name__)

PREDICTION_LOG_ENV = "MADALAW_PREDICTION_LOG"
PREDICTION_LOG_TEXT_ENV = "MADALAW_PREDICTION_LOG_TEXT"


def _first_article_id(result):
    references = result.get("legal_references") or []
    if references and isinstance(references[0], dict):
        return references[0].get("article_id")
    return None


def build_prediction_record(description, result, latency_ms=None):
    """Construit l'événement de monitoring d'une prédiction."""
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "description_length": len(description),
        "word_count": len(description.split()),
        "predicted_category": result.get("predicted_category"),
        "confidence": round(float(result.get("confidence", 0.0)), 6),
        "article_id": _first_article_id(result),
    }

    if latency_ms is not None:
        record["latency_ms"] = round(float(latency_ms), 2)

    log_text = os.environ.get(PREDICTION_LOG_TEXT_ENV, "")
    if log_text.strip().lower() in {"1", "true", "yes", "on"}:
        record["description"] = description

    return record


def log_prediction(description, result, latency_ms=None):
    """Journalise une prédiction sans jamais casser la requête."""
    try:
        record = build_prediction_record(description, result, latency_ms)
        payload = json.dumps(record, ensure_ascii=False)
        logger.info("PREDICTION_EVENT %s", payload)

        log_path = os.environ.get(PREDICTION_LOG_ENV, "").strip()
        if log_path:
            path = Path(log_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as handle:
                handle.write(payload + "\n")
        return record
    except Exception:
        logger.warning(
            "Impossible d'enregistrer l'événement de monitoring.",
            exc_info=True,
        )
        return None
