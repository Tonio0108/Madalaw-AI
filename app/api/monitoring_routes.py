import html
import logging

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import FileResponse, HTMLResponse

from app.services import evidently_monitoring as monitoring


logger = logging.getLogger(__name__)

api_router = APIRouter()
page_router = APIRouter()


@api_router.get("/monitoring/summary")
def monitoring_summary():
    return {
        "storage_source": monitoring.data_source(),
        "report_available": monitoring.report_exists(),
        "summary": monitoring.get_summary(),
    }


@api_router.post("/monitoring/refresh")
def monitoring_refresh():
    try:
        summary = monitoring.generate_report(force=True)
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(error),
        )
    except FileNotFoundError as error:
        logger.exception("Fichier de référence introuvable.")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Le corpus de référence est indisponible sur le serveur."
            ),
        )
    except Exception:
        logger.exception("Erreur pendant la génération du rapport.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Impossible de générer le rapport de monitoring.",
        )
    return {
        "summary": summary,
        "report_url": "/monitoring/report.html",
    }


def _render_page(summary, source, error):
    source_labels = {
        "s3": "Backblaze B2 (S3)",
        "local": "Journal local JSONL",
        "none": "Non configuré",
    }
    source_label = source_labels.get(source, source)
    rows = ""
    metrics_html = ""
    status_text = "Rapport non généré."

    if error:
        status_text = f"Erreur : {html.escape(error)}"
    elif summary:
        drift = bool(summary.get("dataset_drift"))
        badge = "Dérive détectée" if drift else "Pas de dérive détectée"
        status_text = (
            f"Dernière génération : "
            f"{html.escape(str(summary.get('generated_at', 'inconnue')))}"
        )
        metrics_html = f"""
        <div class="cards">
          <div class="card">
            <span class="label">Statut</span>
            <strong class="{'alert' if drift else 'ok'}">{badge}</strong>
          </div>
          <div class="card">
            <span class="label">Colonnes en dérive</span>
            <strong>{int(summary.get('drifted_columns_count', 0))}</strong>
          </div>
          <div class="card">
            <span class="label">Part en dérive</span>
            <strong>{float(summary.get('drifted_columns_share', 0.0)):.0%}</strong>
          </div>
          <div class="card">
            <span class="label">Prédictions analysées</span>
            <strong>{int(summary.get('current_rows', 0))}</strong>
          </div>
        </div>
        """
        columns = summary.get("columns") or []
        if columns:
            body_rows = []
            for column in columns:
                drifted = bool(column.get("drifted"))
                state = (
                    '<span class="tag alert">dérive</span>'
                    if drifted
                    else '<span class="tag ok">stable</span>'
                )
                score = column.get("score")
                threshold = column.get("threshold")
                score_text = (
                    f"{float(score):.4g}" if score is not None else "—"
                )
                threshold_text = (
                    f"{float(threshold):.4g}"
                    if threshold is not None
                    else "—"
                )
                body_rows.append(
                    "<tr>"
                    f"<td>{html.escape(str(column.get('column', '')))}</td>"
                    f"<td>{html.escape(str(column.get('method', '')))}</td>"
                    f"<td>{html.escape(score_text)}</td>"
                    f"<td>{html.escape(threshold_text)}</td>"
                    f"<td>{state}</td>"
                    "</tr>"
                )
            rows = (
                "<table><thead><tr><th>Colonne</th><th>Méthode</th>"
                "<th>Score</th><th>Seuil</th><th>Statut</th></tr></thead>"
                f"<tbody>{''.join(body_rows)}</tbody></table>"
            )
    else:
        status_text = (
            "Aucun rapport disponible pour le moment. Ajoutez des "
            "prédictions puis cliquez sur « Générer le rapport »."
        )

    report_link = ""
    if monitoring.report_exists():
        report_link = (
            '<a class="button secondary" href="/monitoring/report.html" '
            'target="_blank" rel="noopener">Ouvrir le rapport Evidently</a>'
        )

    page = f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MadaLaw AI - Monitoring</title>
<style>
  body {{ font-family: system-ui, -apple-system, Segoe UI, sans-serif;
         background: #f7f3ee; color: #2f2118; margin: 0; padding: 32px; }}
  main {{ max-width: 980px; margin: 0 auto; background: #fff;
          border: 1px solid #e2d5c6; border-radius: 12px; padding: 28px; }}
  h1 {{ margin-top: 0; color: #5c3a21; }}
  .top {{ display: flex; flex-wrap: wrap; align-items: center;
          justify-content: space-between; gap: 12px; }}
  .actions {{ display: flex; gap: 10px; flex-wrap: wrap; }}
  .button {{ border: 1px solid #c9b29a; background: #5c3a21; color: #fff;
             border-radius: 6px; padding: 9px 14px; font-size: .9rem;
             cursor: pointer; text-decoration: none; }}
  .button.secondary {{ background: #fff; color: #5c3a21; }}
  .button:disabled {{ opacity: .6; cursor: wait; }}
  .muted {{ color: #7a6655; font-size: .92rem; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit,
             minmax(170px, 1fr)); gap: 12px; margin: 20px 0; }}
  .card {{ border: 1px solid #e2d5c6; border-radius: 8px; padding: 14px;
           background: #fbf8f4; }}
  .label {{ display: block; color: #7a6655; font-size: .8rem;
            margin-bottom: 4px; }}
  .ok {{ color: #1e6b3a; }}
  .alert {{ color: #a3361f; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 18px;
           font-size: .9rem; }}
  th, td {{ text-align: left; padding: 8px; border-bottom: 1px solid #eee3d7; }}
  .tag {{ padding: 2px 8px; border-radius: 999px; font-size: .78rem;
          background: #e9f5ee; color: #1e6b3a; }}
  .tag.alert {{ background: #fbe9e4; color: #a3361f; }}
  .note {{ margin-top: 18px; font-size: .85rem; color: #7a6655; }}
</style>
</head>
<body>
<main>
  <div class="top">
    <div>
      <h1>Monitoring MadaLaw AI</h1>
      <p class="muted">Rapport de dérive Evidently — source : {html.escape(source_label)}</p>
    </div>
    <div class="actions">
      <button class="button" id="refresh" type="button">Générer le rapport</button>
      {report_link}
    </div>
  </div>
  {metrics_html}
  <p class="muted">{status_text}</p>
  {rows}
  <p class="note">
    Le rapport détaillé Evidently est disponible via le bouton ci-dessus.
    Les prédictions sont stockées sans texte juridique brut par défaut.
  </p>
</main>
<script>
  const button = document.getElementById('refresh');
  if (button) {{
    button.addEventListener('click', async () => {{
      button.disabled = true;
      button.textContent = 'Génération en cours…';
      try {{
        const response = await fetch('/api/v1/monitoring/refresh', {{
          method: 'POST'
        }});
        const data = await response.json().catch(() => ({{}}));
        if (!response.ok) {{
          alert(data.detail || 'Erreur lors de la génération.');
        }}
      }} catch (error) {{
        alert('Erreur réseau lors de la génération du rapport.');
      }}
      window.location.reload();
    }});
  }}
</script>
</body>
</html>"""
    return page


@page_router.get("/monitoring", response_class=HTMLResponse)
def monitoring_page(auto: int = 1):
    source = monitoring.data_source()
    summary = monitoring.get_summary()
    error = None

    if auto and not monitoring.report_exists():
        try:
            summary = monitoring.generate_report(force=False)
        except ValueError as generation_error:
            error = str(generation_error)
        except FileNotFoundError:
            logger.exception("Fichier de référence introuvable.")
            error = (
                "Le corpus de référence est indisponible sur le serveur."
            )
        except Exception:
            logger.exception("Erreur pendant la génération du rapport.")
            error = "Impossible de générer le rapport de monitoring."

    return HTMLResponse(_render_page(summary, source, error))


@page_router.get("/monitoring/report.html")
def monitoring_report():
    path = monitoring.report_html_path()
    if not path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Rapport de monitoring non généré.",
        )
    return FileResponse(path, media_type="text/html")
