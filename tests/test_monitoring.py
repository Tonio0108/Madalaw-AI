import io
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.api.routes import prediction_service
from app.main import app
from app.services import evidently_monitoring, monitoring_service
from app.services.monitoring_service import (
    PREDICTION_LOG_ENV,
    PREDICTION_LOG_TEXT_ENV,
    S3_APP_KEY_ENV,
    S3_BUCKET_ENV,
    S3_ENDPOINT_ENV,
    S3_KEY_ID_ENV,
    S3_PREFIX_ENV,
    S3_REGION_ENV,
    build_prediction_record,
    list_prediction_events,
    log_prediction,
    reset_s3_client,
    s3_settings,
    write_prediction_event,
)
from monitoring.evidently_report import (
    generate_drift_report,
    load_frame,
    prepare_frame,
)

client = TestClient(app)

S3_ENV_NAMES = (
    S3_ENDPOINT_ENV,
    S3_KEY_ID_ENV,
    S3_APP_KEY_ENV,
    S3_BUCKET_ENV,
    S3_REGION_ENV,
    S3_PREFIX_ENV,
    "MADALAW_REPORT_DIR",
)


@pytest.fixture(autouse=True)
def _clean_s3_env(monkeypatch):
    for name in S3_ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
    reset_s3_client()
    yield
    reset_s3_client()

DESCRIPTION = (
    "Un homme a reproduit un livre sans l'autorisation de son auteur."
)

RESULT = {
    "predicted_category": "Contrefaçon d'œuvre de l'esprit",
    "confidence": 0.98,
    "legal_references": [
        {
            "article_id": "Art. 426",
            "law": "Code pénal",
            "article": "Article 426",
        }
    ],
    "disclaimer": "Résultat indicatif.",
}


def test_build_prediction_record_hides_text_by_default(monkeypatch):
    monkeypatch.delenv(PREDICTION_LOG_TEXT_ENV, raising=False)

    record = build_prediction_record(DESCRIPTION, RESULT, latency_ms=12.345)

    assert "description" not in record
    assert record["description_length"] == len(DESCRIPTION)
    assert record["word_count"] == len(DESCRIPTION.split())
    assert record["predicted_category"] == (
        "Contrefaçon d'œuvre de l'esprit"
    )
    assert record["confidence"] == 0.98
    assert record["article_id"] == "Art. 426"
    assert record["latency_ms"] == 12.35
    assert record["timestamp"].endswith("+00:00")


def test_build_prediction_record_can_include_text(monkeypatch):
    monkeypatch.setenv(PREDICTION_LOG_TEXT_ENV, "true")

    record = build_prediction_record(DESCRIPTION, RESULT)

    assert record["description"] == DESCRIPTION


def test_log_prediction_appends_jsonl(monkeypatch, tmp_path):
    log_file = tmp_path / "predictions.jsonl"
    monkeypatch.setenv(PREDICTION_LOG_ENV, str(log_file))
    monkeypatch.delenv(PREDICTION_LOG_TEXT_ENV, raising=False)

    first = log_prediction(DESCRIPTION, RESULT, latency_ms=5)
    second = log_prediction(DESCRIPTION, RESULT, latency_ms=6)

    lines = log_file.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0]) == first
    assert json.loads(lines[1]) == second
    assert "description" not in json.loads(lines[0])


def test_api_prediction_logs_monitoring_event(monkeypatch, caplog):
    monkeypatch.delenv(PREDICTION_LOG_ENV, raising=False)
    monkeypatch.delenv(PREDICTION_LOG_TEXT_ENV, raising=False)
    monkeypatch.setattr(
        prediction_service,
        "predict",
        lambda description: {"description": description, **RESULT},
    )

    with caplog.at_level("INFO"):
        response = client.post(
            "/api/v1/predict",
            json={"description": DESCRIPTION},
        )

    assert response.status_code == 200
    assert "PREDICTION_EVENT" in caplog.text
    assert "Contrefaçon d'œuvre de l'esprit" in caplog.text
    assert DESCRIPTION not in caplog.text


def test_prepare_frame_derives_text_features_and_accepts_predictions():
    frame = pd.DataFrame(
        {
            "faits": ["Un fait simple", "Un second fait plus long"],
            "predicted_category": ["vol", "vol"],
            "confidence": [0.9, 0.8],
            "article_id": ["Art. 1", "Art. 1"],
        }
    )

    prepared = prepare_frame(frame, "test")

    assert list(prepared["description"]) == [
        "Un fait simple",
        "Un second fait plus long",
    ]
    assert list(prepared["description_length"]) == [14, 24]
    assert list(prepared["word_count"]) == [3, 5]
    assert list(prepared["predicted_category"]) == ["vol", "vol"]


def test_generate_drift_report_writes_html_and_summary(tmp_path):
    reference = tmp_path / "reference.csv"
    current = tmp_path / "current.jsonl"

    reference_rows = [
        {
            "description": f"Un homme a commis un vol numero {index}",
            "predicted_category": "vol",
            "confidence": round(0.9 - index * 0.002, 3),
            "article_id": f"Art. {60 + index % 3}",
        }
        for index in range(30)
    ]
    pd.DataFrame(reference_rows).to_csv(reference, index=False)

    with current.open("w", encoding="utf-8") as handle:
        for _ in range(30):
            handle.write(
                json.dumps(
                    {
                        "description_length": 25,
                        "word_count": 6,
                        "predicted_category": "faux",
                        "confidence": 0.2,
                        "article_id": "Art. 999",
                    }
                )
                + "\n"
            )

    output_html = tmp_path / "drift_report.html"
    output_summary = tmp_path / "drift_summary.json"
    summary, html_path, summary_path, workspace_ref = generate_drift_report(
        reference_path=reference,
        current_path=current,
        output_html=output_html,
        output_summary=output_summary,
        include_text=False,
    )

    assert workspace_ref is None
    assert html_path == output_html
    assert summary_path == output_summary
    assert output_html.exists()
    assert output_html.stat().st_size > 1000
    html = output_html.read_text(encoding="utf-8")
    assert "<html" in html
    assert "Data Drift" in html

    saved = json.loads(output_summary.read_text(encoding="utf-8"))
    assert saved == summary
    assert summary["dataset_drift"] is True
    assert summary["reference_rows"] == 30
    assert summary["current_rows"] == 30
    assert summary["features"]["text"] == []
    assert set(summary["features"]["numerical"]) == {
        "confidence",
        "description_length",
        "word_count",
    }
    assert set(summary["features"]["categorical"]) == {
        "predicted_category",
        "article_id",
    }
    by_column = {column["column"]: column for column in summary["columns"]}
    assert by_column["confidence"]["drifted"] is True
    assert by_column["predicted_category"]["drifted"] is True


def test_load_frame_rejects_unsupported_and_empty_files(tmp_path):
    unsupported = tmp_path / "predictions.txt"
    unsupported.write_text("texte", encoding="utf-8")
    empty = tmp_path / "predictions.jsonl"
    empty.write_text("", encoding="utf-8")

    try:
        load_frame(unsupported)
    except ValueError as error:
        assert "Format non supporté" in str(error)
    else:
        raise AssertionError("Format non supporté accepté")

    try:
        load_frame(empty)
    except ValueError as error:
        assert "aucune ligne" in str(error)
    else:
        raise AssertionError("Fichier vide accepté")

def test_generate_drift_report_can_save_to_workspace(tmp_path):
    reference = tmp_path / "reference.csv"
    current = tmp_path / "current.jsonl"
    rows = [
        {
            "description_length": 30 + index,
            "word_count": 6,
            "predicted_category": "vol",
            "confidence": 0.9,
            "article_id": "Art. 379",
        }
        for index in range(12)
    ]
    pd.DataFrame(rows).to_csv(reference, index=False)
    with current.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")

    workspace_path = tmp_path / "workspace"
    summary, _, _, workspace_ref = generate_drift_report(
        reference_path=reference,
        current_path=current,
        output_html=tmp_path / "report.html",
        output_summary=tmp_path / "summary.json",
        include_text=False,
        workspace_path=workspace_path,
        project_name="MadaLaw Test",
    )

    assert workspace_ref is not None
    assert workspace_ref.project_id
    assert workspace_path.exists()
    # le workspace contient le projet
    from evidently.ui.workspace import Workspace
    ws = Workspace.create(str(workspace_path))
    projects = ws.list_projects()
    assert any(p.name == "MadaLaw Test" for p in projects)



def _set_b2_env(monkeypatch):
    monkeypatch.setenv(
        S3_ENDPOINT_ENV, "https://s3.us-west-004.backblazeb2.com"
    )
    monkeypatch.setenv(S3_KEY_ID_ENV, "key-id")
    monkeypatch.setenv(S3_APP_KEY_ENV, "app-key")
    monkeypatch.setenv(S3_BUCKET_ENV, "madalaw-monitoring")


def test_s3_settings_derives_backblaze_region(monkeypatch):
    assert s3_settings() is None

    _set_b2_env(monkeypatch)
    settings = s3_settings()

    assert settings["region"] == "us-west-004"
    assert settings["bucket"] == "madalaw-monitoring"
    assert settings["prefix"] == "madalaw"

    monkeypatch.setenv(S3_PREFIX_ENV, "/custom/prefix/")
    monkeypatch.setenv(S3_REGION_ENV, "eu-central-1")
    settings = s3_settings()
    assert settings["prefix"] == "custom/prefix"
    assert settings["region"] == "eu-central-1"


class FakeS3Client:
    def __init__(self, objects=None):
        self.put_calls = []
        self.objects = objects or {}
        self.list_calls = []

    def put_object(self, **kwargs):
        self.put_calls.append(kwargs)
        return {"ResponseMetadata": {"HTTPStatusCode": 200}}

    def list_objects_v2(self, **kwargs):
        self.list_calls.append(kwargs)
        keys = sorted(self.objects)
        return {
            "Contents": [{"Key": key} for key in keys],
            "IsTruncated": False,
        }

    def get_object(self, Bucket, Key):
        return {"Body": io.BytesIO(self.objects[Key])}


def test_write_prediction_event_puts_json_object():
    settings = {
        "endpoint_url": "https://s3.us-west-004.backblazeb2.com",
        "key_id": "key-id",
        "app_key": "app-key",
        "bucket": "bucket",
        "region": "us-west-004",
        "prefix": "madalaw",
    }
    fake = FakeS3Client()
    record = {"predicted_category": "vol", "confidence": 0.9}

    assert write_prediction_event(record, client=fake, settings=settings) is True

    assert len(fake.put_calls) == 1
    call = fake.put_calls[0]
    assert call["Bucket"] == "bucket"
    assert call["Key"].startswith("madalaw/predictions/")
    assert call["Key"].endswith(".json")
    assert call["ContentType"] == "application/json"
    assert json.loads(call["Body"].decode("utf-8")) == record


def test_write_prediction_event_returns_false_on_error():
    class BrokenClient:
        def put_object(self, **kwargs):
            raise RuntimeError("B2 indisponible")

    settings = {
        "endpoint_url": "https://s3.us-west-004.backblazeb2.com",
        "key_id": "key-id",
        "app_key": "app-key",
        "bucket": "bucket",
        "region": "us-west-004",
        "prefix": "madalaw",
    }
    assert (
        write_prediction_event({}, client=BrokenClient(), settings=settings)
        is False
    )


def test_list_prediction_events_reads_objects_and_limits():
    settings = {
        "endpoint_url": "https://s3.us-west-004.backblazeb2.com",
        "key_id": "key-id",
        "app_key": "app-key",
        "bucket": "bucket",
        "region": "us-west-004",
        "prefix": "madalaw",
    }
    objects = {
        "madalaw/predictions/2026-12-30/a.json": json.dumps(
            {"predicted_category": "vol", "confidence": 0.8}
        ).encode(),
        "madalaw/predictions/2026-12-30/b.json": json.dumps(
            {"predicted_category": "vol", "confidence": 0.9}
        ).encode(),
        "madalaw/predictions/2026-12-30/broken.json": b"{invalid",
        "madalaw/predictions/2026-12-30/ignored.txt": b"ignore",
    }
    fake = FakeS3Client(objects=objects)

    records = list_prediction_events(limit=2, client=fake, settings=settings)

    assert records == [{"predicted_category": "vol", "confidence": 0.9}]
    assert fake.list_calls[0]["Prefix"] == "madalaw/predictions/"


def test_log_prediction_writes_to_s3_when_configured(monkeypatch):
    _set_b2_env(monkeypatch)
    monkeypatch.delenv(PREDICTION_LOG_ENV, raising=False)
    monkeypatch.delenv(PREDICTION_LOG_TEXT_ENV, raising=False)
    captured = []
    monkeypatch.setattr(
        monitoring_service,
        "write_prediction_event",
        lambda record: captured.append(record) or True,
    )

    record = log_prediction(DESCRIPTION, RESULT, latency_ms=4)

    assert captured == [record]


def test_generate_report_uses_events_and_cleans_temp_file(
    monkeypatch, tmp_path
):
    monkeypatch.setenv("MADALAW_REPORT_DIR", str(tmp_path))
    records = [
        {
            "description_length": 40,
            "word_count": 8,
            "predicted_category": "vol",
            "confidence": 0.9,
            "article_id": "Art. 379",
        }
        for _ in range(3)
    ]
    monkeypatch.setattr(
        evidently_monitoring, "fetch_events", lambda limit=2000: records
    )
    captured = {}

    def fake_generate_drift_report(
        reference_path,
        current_path,
        output_html,
        output_summary,
        include_text,
    ):
        captured["include_text"] = include_text
        captured["current_lines"] = current_path.read_text(
            encoding="utf-8"
        ).splitlines()
        output_html.write_text("<html>ok</html>", encoding="utf-8")
        output_summary.write_text("{}", encoding="utf-8")
        return (
            {
                "generated_at": "2026-12-30T10:00:00+00:00",
                "dataset_drift": False,
                "drifted_columns_count": 0,
                "drifted_columns_share": 0.0,
                "current_rows": 3,
                "columns": [],
            },
            output_html,
            output_summary,
            None,
        )

    import monitoring.evidently_report as evidently_report_module

    monkeypatch.setattr(
        evidently_report_module,
        "generate_drift_report",
        fake_generate_drift_report,
    )

    summary = evidently_monitoring.generate_report(force=True)

    assert captured["include_text"] is False
    assert len(captured["current_lines"]) == 3
    assert not (tmp_path / "current_predictions.jsonl").exists()
    assert summary["records_used"] == 3
    assert summary["storage_source"] == "none"
    assert evidently_monitoring.get_summary()["records_used"] == 3


def test_monitoring_api_summary_and_refresh(monkeypatch):
    summary = {
        "generated_at": "2026-12-30T10:00:00+00:00",
        "dataset_drift": True,
        "drifted_columns_count": 2,
        "drifted_columns_share": 0.5,
        "current_rows": 10,
        "columns": [],
    }
    monkeypatch.setattr(evidently_monitoring, "data_source", lambda: "s3")
    monkeypatch.setattr(evidently_monitoring, "report_exists", lambda: True)
    monkeypatch.setattr(evidently_monitoring, "get_summary", lambda: summary)
    monkeypatch.setattr(
        evidently_monitoring, "generate_report", lambda force=True: summary
    )

    response = client.get("/api/v1/monitoring/summary")
    assert response.status_code == 200
    assert response.json()["storage_source"] == "s3"
    assert response.json()["summary"] == summary

    response = client.post("/api/v1/monitoring/refresh")
    assert response.status_code == 200
    assert response.json()["report_url"] == "/monitoring/report.html"

    def fail(force=True):
        raise ValueError("Pas assez de prédictions")

    monkeypatch.setattr(evidently_monitoring, "generate_report", fail)
    response = client.post("/api/v1/monitoring/refresh")
    assert response.status_code == 400
    assert "Pas assez" in response.json()["detail"]


def test_monitoring_page_and_report_route(monkeypatch, tmp_path):
    summary = {
        "generated_at": "2026-12-30T10:00:00+00:00",
        "dataset_drift": True,
        "drifted_columns_count": 2,
        "drifted_columns_share": 1.0,
        "current_rows": 10,
        "columns": [
            {
                "column": "confidence",
                "method": "K-S p_value",
                "score": 0.01,
                "threshold": 0.05,
                "drifted": True,
            }
        ],
    }
    (tmp_path / "drift_report.html").write_text(
        "<html>Evidently report</html>", encoding="utf-8"
    )
    (tmp_path / "drift_summary.json").write_text(
        json.dumps(summary), encoding="utf-8"
    )
    monkeypatch.setenv("MADALAW_REPORT_DIR", str(tmp_path))
    monkeypatch.setattr(evidently_monitoring, "data_source", lambda: "s3")

    response = client.get("/monitoring")
    assert response.status_code == 200
    assert "Monitoring MadaLaw AI" in response.text
    assert "Dérive détectée" in response.text
    assert "confidence" in response.text
    assert "Backblaze B2" in response.text

    report = client.get("/monitoring/report.html")
    assert report.status_code == 200
    assert "Evidently report" in report.text


def test_monitoring_page_reports_generation_error(monkeypatch):
    monkeypatch.setattr(evidently_monitoring, "data_source", lambda: "none")
    monkeypatch.setattr(evidently_monitoring, "report_exists", lambda: False)
    monkeypatch.setattr(evidently_monitoring, "get_summary", lambda: None)

    def fail(force=False):
        raise ValueError("Au moins 2 prédictions sont nécessaires")

    monkeypatch.setattr(evidently_monitoring, "generate_report", fail)

    response = client.get("/monitoring")
    assert response.status_code == 200
    assert "Au moins 2 prédictions" in response.text
