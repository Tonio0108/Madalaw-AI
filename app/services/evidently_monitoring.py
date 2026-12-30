import json
import logging
import os
import tempfile
import threading
from pathlib import Path

from app.services.monitoring_service import (
    is_s3_configured,
    list_prediction_events,
    read_local_prediction_events,
)


logger = logging.getLogger(__name__)

REPORT_DIR_ENV = "MADALAW_REPORT_DIR"
DEFAULT_REPORT_DIR = Path(tempfile.gettempdir()) / "madalaw-monitoring"
REPORT_FILENAME = "drift_report.html"
SUMMARY_FILENAME = "drift_summary.json"

_generation_lock = threading.Lock()


def report_dir():
    directory = Path(os.environ.get(REPORT_DIR_ENV, DEFAULT_REPORT_DIR))
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def report_html_path():
    return report_dir() / REPORT_FILENAME


def report_summary_path():
    return report_dir() / SUMMARY_FILENAME


def report_exists():
    return report_html_path().exists() and report_summary_path().exists()


def data_source():
    if is_s3_configured():
        return "s3"
    if os.environ.get("MADALAW_PREDICTION_LOG", "").strip():
        return "local"
    return "none"


def fetch_events(limit=2000):
    if is_s3_configured():
        return list_prediction_events(limit=limit)
    return read_local_prediction_events(limit=limit)


def get_summary():
    path = report_summary_path()
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        logger.warning(
            "Résumé de monitoring illisible : %s",
            path,
            exc_info=True,
        )
        return None


def generate_report(
    reference_path=None,
    limit=2000,
    include_text=None,
    force=True,
):
    """Génère le rapport Evidently courant à partir des événements stockés."""
    with _generation_lock:
        records = fetch_events(limit=limit)
        if len(records) < 2:
            raise ValueError(
                "Au moins 2 prédictions sont nécessaires pour générer "
                "le rapport de dérive."
            )

        if not force and report_exists():
            summary = get_summary()
            if summary is not None:
                return summary

        # Import tardif pour ne pas charger Evidently au démarrage de l'API.
        from monitoring.evidently_report import (
            DEFAULT_REFERENCE,
            generate_drift_report,
        )

        output_dir = report_dir()
        current_path = output_dir / "current_predictions.jsonl"
        payload = "\n".join(
            json.dumps(record, ensure_ascii=False) for record in records
        )

        try:
            current_path.write_text(payload + "\n", encoding="utf-8")
            if include_text is None:
                include_text = any(
                    isinstance(record.get("description"), str)
                    and record.get("description")
                    for record in records
                )
            summary, output_html, output_summary, _ = (
                generate_drift_report(
                    reference_path=reference_path or DEFAULT_REFERENCE,
                    current_path=current_path,
                    output_html=report_html_path(),
                    output_summary=report_summary_path(),
                    include_text=include_text,
                )
            )
        finally:
            try:
                current_path.unlink(missing_ok=True)
            except OSError:
                logger.warning(
                    "Impossible de supprimer le fichier temporaire %s",
                    current_path,
                    exc_info=True,
                )

        summary["storage_source"] = data_source()
        summary["records_used"] = len(records)
        output_summary.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return summary
