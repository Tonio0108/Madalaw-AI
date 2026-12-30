"""Rapport de dérive Evidently pour MadaLaw AI.

Compare un jeu de référence (corpus d'entraînement par défaut) à des
prédictions observées (journal JSONL ou CSV) et produit un rapport HTML
ainsi qu'un résumé JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import pandas as pd


# Evidently 0.7.x importe encore ``infer_dtype_from_object`` depuis pandas,
# supprimée dans pandas 3.x. On fournit un équivalent minimal avant l'import.
def _ensure_pandas_compat():
    import pandas.core.dtypes.common as common

    if hasattr(common, "infer_dtype_from_object"):
        return

    from pandas.api.types import pandas_dtype
    from pandas.core.dtypes.inference import is_list_like

    def infer_dtype_from_object(dtype):
        try:
            resolved = pandas_dtype(dtype)
            if resolved is None:
                return object
            return resolved.type
        except Exception as error:
            if is_list_like(dtype):
                return tuple(
                    infer_dtype_from_object(item) for item in dtype
                )
            raise TypeError(f"Type de colonne invalide : {dtype}") from error

    common.infer_dtype_from_object = infer_dtype_from_object


_ensure_pandas_compat()

from evidently import DataDefinition, Dataset, Report  # noqa: E402
from evidently.presets import DataDriftPreset  # noqa: E402


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_REFERENCE = (
    PROJECT_ROOT / "models" / "Training" / "data" / "raw" / "cas.csv"
)
DEFAULT_CURRENT = PROJECT_ROOT / "monitoring" / "predictions.jsonl"
DEFAULT_OUTPUT_HTML = (
    PROJECT_ROOT / "monitoring" / "reports" / "drift_report.html"
)
DEFAULT_OUTPUT_SUMMARY = (
    PROJECT_ROOT / "monitoring" / "reports" / "drift_summary.json"
)
DEFAULT_WORKSPACE = PROJECT_ROOT / "monitoring" / "workspace"
DEFAULT_PROJECT_NAME = "MadaLaw AI - Monitoring"

TEXT_CANDIDATES = ("description",)
NUMERIC_CANDIDATES = (
    "confidence",
    "description_length",
    "word_count",
)
CATEGORICAL_CANDIDATES = ("predicted_category", "article_id")


def load_frame(path: Path) -> pd.DataFrame:
    """Charge un CSV ou un JSONL de prédictions."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Fichier introuvable : {path}")

    suffix = path.suffix.lower()
    if suffix in {".jsonl", ".ndjson"}:
        records = []
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Ligne JSON invalide dans {path} "
                        f"(ligne {line_number}) : {error}"
                    ) from error
        frame = pd.DataFrame(records)
    elif suffix == ".csv":
        frame = pd.read_csv(path)
    else:
        raise ValueError(
            f"Format non supporté pour {path} (CSV ou JSONL attendu)."
        )

    if frame.empty:
        raise ValueError(f"Le fichier {path} ne contient aucune ligne.")
    return frame


def _derive_text_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    if "description" not in frame.columns:
        for source_column in ("faits", "text"):
            if source_column in frame.columns:
                frame = frame.rename(
                    columns={source_column: "description"}
                )
                break

    if "description" in frame.columns:
        text = frame["description"].fillna("").astype(str)
        if "description_length" not in frame.columns:
            frame["description_length"] = text.str.len()
        if "word_count" not in frame.columns:
            frame["word_count"] = text.str.split().str.len()

    return frame


def _predict_texts(texts: pd.Series) -> dict[str, list]:
    # Permet d'exécuter le script directement (python monitoring/...).
    if str(PROJECT_ROOT) not in sys.path:
        sys.path.insert(0, str(PROJECT_ROOT))

    from app.services.prediction_service import PredictionService

    service = PredictionService()
    service.load_model()

    categories = []
    confidences = []
    article_ids = []

    for text in texts:
        result = service.predict(str(text))
        categories.append(result.get("predicted_category"))
        confidences.append(float(result.get("confidence", 0.0)))
        references = result.get("legal_references") or []
        if references and isinstance(references[0], dict):
            article_ids.append(references[0].get("article_id"))
        else:
            article_ids.append(None)

    return {
        "predicted_category": categories,
        "confidence": confidences,
        "article_id": article_ids,
    }


@lru_cache(maxsize=4)
def _prepare_reference_cached(path_str: str, mtime_ns: int) -> pd.DataFrame:
    path = Path(path_str)
    return prepare_frame(load_frame(path), str(path))


def _prepare_reference(path: Path) -> pd.DataFrame:
    resolved = path.resolve()
    mtime_ns = resolved.stat().st_mtime_ns
    return _prepare_reference_cached(str(resolved), mtime_ns).copy()


def prepare_frame(frame: pd.DataFrame, source_name: str) -> pd.DataFrame:
    """Prépare les colonnes de monitoring (longueur, prédictions...)."""
    frame = _derive_text_features(frame)

    needs_prediction = (
        "predicted_category" not in frame.columns
        or "confidence" not in frame.columns
    )
    if needs_prediction:
        if "description" not in frame.columns:
            raise ValueError(
                f"{source_name} doit contenir une colonne texte "
                "('description' ou 'faits') pour calculer les prédictions."
            )
        predictions = _predict_texts(frame["description"])
        for column, values in predictions.items():
            if column not in frame.columns:
                frame[column] = values

    return frame


def select_features(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    include_text: bool = True,
):
    """Sélectionne les colonnes communes et leur type Evidently."""
    text_columns = []
    if include_text:
        text_columns = [
            column
            for column in TEXT_CANDIDATES
            if column in reference.columns
            and column in current.columns
        ]

    numeric_columns = [
        column
        for column in NUMERIC_CANDIDATES
        if column in reference.columns and column in current.columns
    ]
    categorical_columns = [
        column
        for column in CATEGORICAL_CANDIDATES
        if column in reference.columns and column in current.columns
    ]

    # Une colonne catégorielle identique partout ne peut pas dériver.
    for column in list(categorical_columns):
        values = pd.concat(
            [reference[column], current[column]],
            ignore_index=True,
        ).dropna().astype(str)
        if values.nunique() < 2:
            categorical_columns.remove(column)

    if not (text_columns or numeric_columns or categorical_columns):
        raise ValueError(
            "Aucune colonne commune exploitable pour le monitoring. "
            f"Référence : {sorted(reference.columns)} ; "
            f"courant : {sorted(current.columns)}"
        )

    return text_columns, numeric_columns, categorical_columns


def _clean_view(
    frame: pd.DataFrame,
    text_columns,
    numeric_columns,
    categorical_columns,
    name: str,
) -> pd.DataFrame:
    columns = text_columns + numeric_columns + categorical_columns
    view = frame[columns].copy()

    for column in numeric_columns:
        view[column] = pd.to_numeric(view[column], errors="coerce")
    for column in text_columns + categorical_columns:
        view[column] = view[column].fillna("").astype(str)

    if numeric_columns:
        view = view.dropna(subset=numeric_columns)
    if len(view) < 2:
        raise ValueError(
            f"Le jeu {name} doit contenir au moins 2 lignes valides "
            "pour calculer la dérive."
        )
    return view.reset_index(drop=True)


def _to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _build_summary(
    snapshot,
    reference_path,
    current_path,
    reference_rows,
    current_rows,
    text_columns,
    numeric_columns,
    categorical_columns,
):
    raw = json.loads(snapshot.json())
    metrics = raw.get("metrics", [])
    tests = raw.get("tests", [])
    tests_by_metric = {
        test.get("metric_config", {}).get("metric_id"): test
        for test in tests
    }

    drifted_count = 0
    drifted_share = 0.0
    drift_share_threshold = 0.5
    columns_summary = []

    for metric in metrics:
        config = metric.get("config", {})
        metric_type = config.get("type", "")
        if metric_type.endswith("DriftedColumnsCount"):
            value = metric.get("value", {})
            drifted_count = int(round(float(value.get("count", 0))))
            drifted_share = float(value.get("share", 0.0))
            drift_share_threshold = float(
                config.get("drift_share", 0.5)
            )
        elif metric_type.endswith("ValueDrift"):
            test = tests_by_metric.get(metric.get("id"), {})
            columns_summary.append(
                {
                    "column": config.get("column"),
                    "method": config.get("method"),
                    "score": _to_float(metric.get("value")),
                    "threshold": _to_float(config.get("threshold")),
                    "drifted": test.get("status") == "FAIL",
                }
            )

    overall_test = next(
        (
            test
            for test in tests
            if "Share of Drifted Columns" in test.get("name", "")
        ),
        None,
    )
    if overall_test is not None:
        dataset_drift = overall_test.get("status") == "FAIL"
    else:
        dataset_drift = drifted_share >= drift_share_threshold

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "reference": str(reference_path),
        "current": str(current_path),
        "reference_rows": reference_rows,
        "current_rows": current_rows,
        "features": {
            "text": text_columns,
            "numerical": numeric_columns,
            "categorical": categorical_columns,
        },
        "drifted_columns_count": drifted_count,
        "drifted_columns_share": drifted_share,
        "drift_share_threshold": drift_share_threshold,
        "dataset_drift": dataset_drift,
        "columns": columns_summary,
    }


def _save_to_workspace(snapshot, workspace_path, project_name, run_name=None):
    """Enregistre le snapshot dans un workspace Evidently (UI locale)."""
    from evidently.ui.workspace import Workspace

    workspace = Workspace.create(str(workspace_path))
    project = None
    for candidate in workspace.list_projects():
        if candidate.name == project_name:
            project = candidate
            break
    if project is None:
        project = workspace.create_project(project_name)
        project.description = (
            "Monitoring de dérive des prédictions MadaLaw AI."
        )
        project.save()

    return workspace.add_run(project.id, snapshot, name=run_name)


def generate_drift_report(
    reference_path=DEFAULT_REFERENCE,
    current_path=DEFAULT_CURRENT,
    output_html=DEFAULT_OUTPUT_HTML,
    output_summary=DEFAULT_OUTPUT_SUMMARY,
    include_text=True,
    workspace_path=None,
    project_name=DEFAULT_PROJECT_NAME,
):
    """Génère le rapport HTML Evidently et son résumé JSON."""
    reference_path = Path(reference_path)
    current_path = Path(current_path)
    output_html = Path(output_html)
    output_summary = Path(output_summary)
    workspace_path = Path(workspace_path) if workspace_path else None

    reference = _prepare_reference(reference_path)
    current = prepare_frame(load_frame(current_path), str(current_path))

    text_columns, numeric_columns, categorical_columns = select_features(
        reference, current, include_text=include_text
    )

    reference_view = _clean_view(
        reference,
        text_columns,
        numeric_columns,
        categorical_columns,
        "de référence",
    )
    current_view = _clean_view(
        current,
        text_columns,
        numeric_columns,
        categorical_columns,
        "courant",
    )

    definition = DataDefinition(
        text_columns=text_columns or None,
        numerical_columns=numeric_columns or None,
        categorical_columns=categorical_columns or None,
    )
    report = Report(
        metrics=[DataDriftPreset()],
        include_tests=True,
    )
    snapshot = report.run(
        current_data=Dataset.from_pandas(
            current_view, data_definition=definition
        ),
        reference_data=Dataset.from_pandas(
            reference_view, data_definition=definition
        ),
    )

    output_html.parent.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(str(output_html))

    summary = _build_summary(
        snapshot=snapshot,
        reference_path=reference_path,
        current_path=current_path,
        reference_rows=len(reference_view),
        current_rows=len(current_view),
        text_columns=text_columns,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
    )
    output_summary.parent.mkdir(parents=True, exist_ok=True)
    output_summary.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    workspace_ref = None
    if workspace_path is not None:
        run_name = f"drift-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
        workspace_ref = _save_to_workspace(
            snapshot=snapshot,
            workspace_path=workspace_path,
            project_name=project_name,
            run_name=run_name,
        )

    return summary, output_html, output_summary, workspace_ref


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Génère un rapport de dérive Evidently entre le corpus de "
            "référence et des prédictions observées."
        )
    )
    parser.add_argument(
        "--reference",
        type=Path,
        default=DEFAULT_REFERENCE,
        help="CSV de référence (par défaut : corpus d'entraînement).",
    )
    parser.add_argument(
        "--current",
        type=Path,
        default=DEFAULT_CURRENT,
        help=(
            "Prédictions observées en JSONL ou CSV "
            "(par défaut : monitoring/predictions.jsonl)."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_HTML,
        help="Chemin du rapport HTML Evidently.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=DEFAULT_OUTPUT_SUMMARY,
        help="Chemin du résumé JSON.",
    )
    parser.add_argument(
        "--no-text",
        action="store_true",
        help="Ne pas inclure la colonne texte dans l'analyse de dérive.",
    )
    parser.add_argument(
        "--workspace",
        nargs="?",
        const=DEFAULT_WORKSPACE,
        type=Path,
        default=None,
        help=(
            "Enregistre aussi le snapshot dans un workspace Evidently "
            "(UI locale). Défaut si option présente : monitoring/workspace."
        ),
    )
    parser.add_argument(
        "--project-name",
        default=DEFAULT_PROJECT_NAME,
        help="Nom du projet Evidently dans le workspace.",
    )
    args = parser.parse_args(argv)

    summary, output_html, output_summary, workspace_ref = generate_drift_report(
        reference_path=args.reference,
        current_path=args.current,
        output_html=args.output,
        output_summary=args.summary,
        include_text=not args.no_text,
        workspace_path=args.workspace,
        project_name=args.project_name,
    )

    print(f"Rapport HTML : {output_html}")
    print(f"Résumé JSON  : {output_summary}")
    if workspace_ref is not None:
        print(f"Workspace    : {args.workspace}")
        print(f"Projet UI    : {args.project_name} ({workspace_ref.project_id})")
    print(
        "Dérive détectée : "
        f"{'OUI' if summary['dataset_drift'] else 'NON'} "
        f"({summary['drifted_columns_count']} colonne(s) sur "
        f"{len(summary['features']['text']) + len(summary['features']['numerical']) + len(summary['features']['categorical'])}, "
        f"part {summary['drifted_columns_share']:.2f})"
    )
    for column in summary["columns"]:
        state = "dérive" if column["drifted"] else "stable"
        print(
            f"  - {column['column']}: score={column['score']} "
            f"seuil={column['threshold']} [{state}]"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
