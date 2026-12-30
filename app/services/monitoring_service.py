import json
import logging
import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path


logger = logging.getLogger(__name__)

PREDICTION_LOG_ENV = "MADALAW_PREDICTION_LOG"
PREDICTION_LOG_TEXT_ENV = "MADALAW_PREDICTION_LOG_TEXT"

# Backblaze B2 (API compatible S3)
S3_ENDPOINT_ENV = "MADALAW_S3_ENDPOINT_URL"
S3_KEY_ID_ENV = "MADALAW_S3_KEY_ID"
S3_APP_KEY_ENV = "MADALAW_S3_APP_KEY"
S3_BUCKET_ENV = "MADALAW_S3_BUCKET"
S3_REGION_ENV = "MADALAW_S3_REGION"
S3_PREFIX_ENV = "MADALAW_S3_PREFIX"
DEFAULT_S3_PREFIX = "madalaw"

_s3_client = None
_s3_client_key = None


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


def s3_settings():
    """Retourne la configuration B2/S3 si complète, sinon None."""
    endpoint = os.environ.get(S3_ENDPOINT_ENV, "").strip()
    key_id = os.environ.get(S3_KEY_ID_ENV, "").strip()
    app_key = os.environ.get(S3_APP_KEY_ENV, "").strip()
    bucket = os.environ.get(S3_BUCKET_ENV, "").strip()

    if not (endpoint and key_id and app_key and bucket):
        return None

    region = os.environ.get(S3_REGION_ENV, "").strip()
    if not region:
        host = endpoint.split("://", 1)[-1].split("/", 1)[0]
        match = re.match(r"s3\.([^.]+)\.backblazeb2\.com$", host)
        region = match.group(1) if match else "us-east-1"

    prefix = os.environ.get(S3_PREFIX_ENV, DEFAULT_S3_PREFIX)
    prefix = prefix.strip().strip("/") or DEFAULT_S3_PREFIX

    return {
        "endpoint_url": endpoint,
        "key_id": key_id,
        "app_key": app_key,
        "bucket": bucket,
        "region": region,
        "prefix": prefix,
    }


def is_s3_configured():
    return s3_settings() is not None


def reset_s3_client():
    """Réinitialise le client S3 en cache (utile pour les tests)."""
    global _s3_client, _s3_client_key
    _s3_client = None
    _s3_client_key = None


def get_s3_client(settings=None):
    """Retourne un client boto3 S3 configuré pour B2."""
    global _s3_client, _s3_client_key

    settings = settings or s3_settings()
    if settings is None:
        raise RuntimeError("Stockage S3/B2 non configuré.")

    client_key = (
        settings["endpoint_url"],
        settings["key_id"],
        settings["app_key"],
        settings["region"],
    )
    if _s3_client is not None and _s3_client_key == client_key:
        return _s3_client

    import boto3
    from botocore.config import Config

    client = boto3.client(
        "s3",
        endpoint_url=settings["endpoint_url"],
        aws_access_key_id=settings["key_id"],
        aws_secret_access_key=settings["app_key"],
        region_name=settings["region"],
        config=Config(
            signature_version="s3v4",
            connect_timeout=5,
            read_timeout=15,
            retries={"max_attempts": 2, "mode": "standard"},
        ),
    )
    _s3_client = client
    _s3_client_key = client_key
    return client


def write_prediction_event(record, client=None, settings=None):
    """Écrit un événement de prédiction dans B2/S3 (objet JSON par événement)."""
    settings = settings or s3_settings()
    if settings is None:
        return False

    try:
        if client is None:
            client = get_s3_client(settings)
        now = datetime.now(timezone.utc)
        key = (
            f"{settings['prefix']}/predictions/{now.strftime('%Y-%m-%d')}/"
            f"{now.strftime('%Y%m%dT%H%M%S%fZ')}-{uuid.uuid4().hex[:8]}.json"
        )
        client.put_object(
            Bucket=settings["bucket"],
            Key=key,
            Body=json.dumps(record, ensure_ascii=False).encode("utf-8"),
            ContentType="application/json",
        )
        return True
    except Exception:
        logger.warning(
            "Impossible d'enregistrer la prédiction dans B2/S3.",
            exc_info=True,
        )
        return False


def list_prediction_events(limit=2000, client=None, settings=None):
    """Lit les événements de prédiction stockés dans B2/S3."""
    settings = settings or s3_settings()
    if settings is None:
        return []

    try:
        if client is None:
            client = get_s3_client(settings)
        prefix = f"{settings['prefix']}/predictions/"
        keys = []
        token = None
        while True:
            kwargs = {"Bucket": settings["bucket"], "Prefix": prefix}
            if token:
                kwargs["ContinuationToken"] = token
            response = client.list_objects_v2(**kwargs)
            for item in response.get("Contents", []) or []:
                key = item.get("Key")
                if key and key.endswith(".json"):
                    keys.append(key)
            if not response.get("IsTruncated"):
                break
            token = response.get("NextContinuationToken")
            if not token:
                break

        keys.sort()
        if limit and len(keys) > limit:
            keys = keys[-limit:]

        records = []
        for key in keys:
            try:
                response = client.get_object(
                    Bucket=settings["bucket"], Key=key
                )
                payload = response["Body"].read()
                if isinstance(payload, bytes):
                    payload = payload.decode("utf-8")
                record = json.loads(payload)
                if isinstance(record, dict):
                    records.append(record)
            except Exception:
                logger.warning(
                    "Événement B2/S3 illisible ignoré : %s",
                    key,
                    exc_info=True,
                )
        return records
    except Exception:
        logger.warning(
            "Impossible de lire les événements depuis B2/S3.",
            exc_info=True,
        )
        return []


def read_local_prediction_events(path=None, limit=2000):
    """Lit un journal JSONL local de prédictions."""
    path = path or os.environ.get(PREDICTION_LOG_ENV, "")
    if not path:
        return []

    file_path = Path(path)
    if not file_path.exists():
        return []

    records = []
    try:
        with file_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(record, dict):
                    records.append(record)
    except OSError:
        logger.warning(
            "Impossible de lire le journal local de prédictions.",
            exc_info=True,
        )
        return []

    if limit and len(records) > limit:
        records = records[-limit:]
    return records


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

        if is_s3_configured():
            write_prediction_event(record)

        return record
    except Exception:
        logger.warning(
            "Impossible d'enregistrer l'événement de monitoring.",
            exc_info=True,
        )
        return None
