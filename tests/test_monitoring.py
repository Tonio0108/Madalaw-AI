import json

import pandas as pd
from fastapi.testclient import TestClient

from app.api.routes import prediction_service
from app.main import app
from app.services.monitoring_service import (
    PREDICTION_LOG_ENV,
    PREDICTION_LOG_TEXT_ENV,
    build_prediction_record,
    log_prediction,
)
from monitoring.evidently_report import (
    generate_drift_report,
    load_frame,
    prepare_frame,
)

client = TestClient(app)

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

