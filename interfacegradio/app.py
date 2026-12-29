import base64
import os
from pathlib import Path

import gradio as gr
import requests

PORT = os.environ.get("PORT", "8000")
API_URL = os.environ.get(
    "MADALAW_API_URL",
    f"http://127.0.0.1:{PORT}/api/v1/predict",
)
MIN_LENGTH = 20

EXAMPLES = [
    "Il a reproduit un livre sans l'autorisation de l'auteur.",
    "Trois hommes ont cambriolé une maison habitée.",
    "Un homme a vu son voisin se noyer et n'a rien fait alors qu'il pouvait l'aider sans danger.",
]

IMAGE_PATH = Path(__file__).parent / "image" / "balance.avif"
IMAGE_DATA_URI = (
    "data:image/avif;base64,"
    + base64.b64encode(IMAGE_PATH.read_bytes()).decode("ascii")
)

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body {
    margin: 0 !important;
    overflow-x: hidden !important;
    overflow-y: auto !important;
}

body {
    background: #ffffff !important;
    color: #3d2b1f !important;
}

.gradio-container {
    max-width: 100% !important;
    width: 100% !important;
    height: auto !important;
    margin: 0 !important;
    padding: 0 !important;
    font-family: 'Inter', system-ui, sans-serif !important;
    background: #ffffff !important;
    min-height: 100vh !important;
    overflow: visible !important;
    border-radius: 0 !important;
}

.gradio-container .contain,
.gradio-container .main {
    padding: 0 !important;
    max-width: 100% !important;
    overflow: visible !important;
}

/* ---------- Accueil ---------- */
#page-accueil {
    min-height: 100vh;
    margin-left: 32vw;
    width: 68vw;
    padding: 40px 48px;
    box-sizing: border-box;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: stretch;
    gap: 16px;
}

.corner-image {
    position: fixed;
    left: 0;
    top: 0;
    width: 32vw;
    height: 100vh;
    background: #ffffff;
    object-fit: contain;
    object-position: center;
    z-index: 1;
}

.hero h1 {
    margin: 0 0 10px;
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(90deg, #5c3a21, #a86b2d, #e0a800);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.hero p {
    margin: 0;
    max-width: 640px;
    color: #6b5545;
    font-size: 1.05rem;
    line-height: 1.6;
}

.features {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 12px;
    margin: 22px 0 10px;
}

.feature-card {
    background: #faf7f2;
    border: 1px solid #eadfce;
    border-radius: 8px;
    padding: 14px;
}

.feature-card h3 {
    margin: 0 0 6px;
    font-size: 0.95rem;
    color: #5c3a21;
}

.feature-card p {
    margin: 0;
    font-size: 0.86rem;
    color: #8a7361;
    line-height: 1.45;
}

.cta-btn {
    align-self: flex-start;
    width: auto !important;
    min-width: 0 !important;
    background: #8b5e3c !important;
    border: none !important;
    border-radius: 6px !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    font-size: 0.95rem !important;
    padding: 0.55rem 1.2rem !important;
    box-shadow: none !important;
    transition: background 0.15s ease !important;
}

.cta-btn:hover {
    background: #6f4a2f !important;
    color: #ffffff !important;
    transform: translateY(-1px);
}

/* ---------- Analyse ---------- */
#page-analyse {
    width: 100%;
    max-width: 1200px;
    margin: 0 auto;
    padding: 14px 24px 28px;
    box-sizing: border-box;
    min-height: 100vh;
}

.topbar {
    display: flex !important;
    align-items: center !important;
    justify-content: flex-start !important;
    flex-wrap: wrap !important;
    gap: 8px !important;
    margin-bottom: 10px !important;
    padding-right: 124px !important;
}

.topbar-title {
    flex: 1 1 auto;
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 1.2rem;
    font-weight: 700;
    color: #5c3a21;
}

.topbar-icon {
    width: 22px;
    height: 22px;
    object-fit: contain;
}

.secondary-btn {
    background: #ffffff !important;
    border: 1px solid #c9b29a !important;
    box-shadow: none !important;
    color: #5c3a21 !important;
    border-radius: 6px !important;
    width: auto !important;
    min-width: 0 !important;
    height: auto !important;
    min-height: 0 !important;
    padding: 0.35rem 0.75rem !important;
    font-size: 0.85rem !important;
    line-height: 1.2 !important;
    margin: 0 !important;
}

.secondary-btn:hover {
    background: #f5ece0 !important;
    color: #5c3a21 !important;
}

#btn-history,
#btn-retour {
    position: static !important;
    z-index: auto !important;
}

footer[aria-label="Gradio footer navigation"] {
    position: fixed !important;
    top: 14px !important;
    right: max(14px, calc((100vw - 1200px) / 2 + 24px)) !important;
    left: auto !important;
    bottom: auto !important;
    z-index: 60 !important;
    display: flex !important;
    align-items: center !important;
    width: auto !important;
    height: auto !important;
    margin: 0 !important;
    padding: 0 !important;
    background: transparent !important;
    border: none !important;
    gap: 0 !important;
}

footer[aria-label="Gradio footer navigation"] .divider {
    display: none !important;
}

footer[aria-label="Gradio footer navigation"] button.settings {
    display: inline-flex !important;
    align-items: center !important;
    gap: 6px !important;
    width: auto !important;
    height: auto !important;
    min-height: 0 !important;
    margin: 0 !important;
    padding: 0.35rem 0.75rem !important;
    background: #ffffff !important;
    border: 1px solid #c9b29a !important;
    border-radius: 6px !important;
    box-shadow: none !important;
    color: #5c3a21 !important;
    font-size: 0.85rem !important;
    font-weight: 500 !important;
    line-height: 1.2 !important;
    cursor: pointer !important;
}

footer[aria-label="Gradio footer navigation"] button.settings:hover {
    background: #f5ece0 !important;
    color: #5c3a21 !important;
}

footer[aria-label="Gradio footer navigation"] button.settings img {
    width: 14px !important;
    height: 14px !important;
}

.analysis-layout {
    align-items: stretch !important;
    gap: 0 !important;
}

.analysis-input {
    padding-right: 22px !important;
}

.analysis-result {
    min-height: 440px;
    border-left: 1px solid #eadfce;
    padding-left: 24px !important;
    padding-top: 2px !important;
    box-sizing: border-box;
}

.card {
    background: #ffffff !important;
    border: 1px solid #eadfce !important;
    border-radius: 8px !important;
    padding: 14px !important;
    box-shadow: 0 4px 14px rgba(92, 58, 33, 0.06) !important;
    box-sizing: border-box !important;
    min-width: 0 !important;
}

.analysis-card {
    padding: 20px !important;
}

.card label,
.card .label-wrap,
.card span[data-testid="block-info"] {
    color: #3d2b1f !important;
    background: transparent !important;
    padding: 0 0 4px !important;
    font-weight: 700 !important;
}

.card textarea,
.card input {
    background: #f7f5f2 !important;
    color: #1f2937 !important;
    border: 1px solid #ded4c7 !important;
    border-radius: 6px !important;
    box-shadow: none !important;
    outline: none !important;
}

.card textarea:focus,
.card input:focus {
    border-color: #a86b2d !important;
    box-shadow: 0 0 0 2px rgba(168, 107, 45, 0.15) !important;
}

.result-box {
    display: flex;
    flex-direction: column;
    gap: 10px;
}

.result-box .markdown,
.gradio-container .markdown p,
.gradio-container .markdown li {
    color: #3d2b1f !important;
    overflow-wrap: anywhere;
}

.desc-header {
    align-items: center !important;
    justify-content: flex-start !important;
    flex-wrap: wrap !important;
    gap: 8px !important;
    padding: 0 !important;
    min-height: 0 !important;
    margin: 0 0 6px !important;
}

.desc-label {
    font-weight: 700;
    font-size: 0.95rem;
    color: #3d2b1f;
}

.upload-row {
    padding: 0 !important;
    margin: 0 !important;
    min-height: 0 !important;
    gap: 0 !important;
    justify-content: flex-start !important;
}

#btn-upload,
#btn-upload button {
    width: auto !important;
    max-width: 100% !important;
    min-width: 0 !important;
    height: auto !important;
    min-height: 0 !important;
    background: #f7f5f2 !important;
    border: 1px solid #c9b29a !important;
    border-radius: 6px !important;
    padding: 0.35rem 0.65rem !important;
    font-size: 0.8rem !important;
    font-weight: 600 !important;
    color: #5c3a21 !important;
    margin: 0 !important;
    box-shadow: none !important;
}

#btn-upload:hover,
#btn-upload button:hover {
    background: #efe4d6 !important;
    color: #5c3a21 !important;
}

.action-row {
    gap: 8px !important;
    align-items: center !important;
    padding: 0 !important;
    margin-top: 8px !important;
}

.action-row .primary-btn,
.action-row .secondary-btn {
    flex: 1 1 0 !important;
    width: 0 !important;
    min-width: 0 !important;
    min-height: 40px !important;
    padding: 0.4rem 0.8rem !important;
    box-sizing: border-box !important;
    margin: 0 !important;
}

.primary-btn {
    background: #16a34a !important;
    border: none !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    border-radius: 6px !important;
    box-shadow: none !important;
}

.primary-btn:hover {
    background: #15803d !important;
}

.gr-examples {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    margin-top: 14px !important;
}

/* ---------- Historique ---------- */
#sidebar-overlay {
    position: fixed !important;
    inset: 0 !important;
    width: 100vw !important;
    height: 100vh !important;
    padding: 0 !important;
    margin: 0 !important;
    border: none !important;
    border-radius: 0 !important;
    background: rgba(60, 40, 20, 0.25) !important;
    z-index: 45 !important;
    min-width: 0 !important;
    box-shadow: none !important;
}

#history-sidebar {
    position: fixed !important;
    left: 0 !important;
    top: 0 !important;
    width: 320px !important;
    max-width: 88vw !important;
    height: 100vh !important;
    background: #ffffff !important;
    box-shadow: 6px 0 24px rgba(92, 58, 33, 0.18) !important;
    padding: 18px 16px !important;
    box-sizing: border-box !important;
    z-index: 50 !important;
    overflow-y: auto !important;
    display: flex !important;
    flex-direction: column !important;
    gap: 12px !important;
}

.sidebar-head {
    display: flex !important;
    align-items: center !important;
    justify-content: space-between !important;
    gap: 8px !important;
    padding: 0 !important;
}

.sidebar-title {
    font-weight: 700;
    color: #5c3a21;
    font-size: 1.05rem;
}

.sidebar-hint {
    color: #8a7361;
    font-size: 0.8rem;
    line-height: 1.4;
}

#history-dropdown {
    width: 100% !important;
}

#history-dropdown .wrap,
#history-dropdown > div {
    display: flex !important;
    flex-direction: column !important;
    gap: 8px !important;
    align-items: stretch !important;
}

#history-dropdown label {
    color: #3d2b1f !important;
    background: #f7f5f2 !important;
    padding: 8px 10px !important;
    margin: 0 !important;
    width: 100% !important;
    cursor: pointer !important;
    border-radius: 6px !important;
    text-align: left !important;
}

#history-dropdown label:hover {
    background: #efe4d6 !important;
}

/* ---------- Responsive ---------- */
@media (max-width: 900px) {
    .analysis-layout {
        flex-direction: column !important;
    }

    .analysis-layout > * {
        width: 100% !important;
        max-width: 100% !important;
        flex: 1 1 auto !important;
    }

    .analysis-input {
        padding-right: 0 !important;
    }

    .analysis-result {
        min-height: 0;
        border-left: none;
        border-top: 1px solid #eadfce;
        padding-left: 0 !important;
        padding-top: 20px !important;
    }
}

@media (max-width: 760px) {
    #page-accueil {
        min-height: 0;
        margin-left: 0;
        width: 100%;
        padding: 16px;
        justify-content: flex-start;
    }

    .corner-image {
        position: static;
        width: 100%;
        height: 150px;
        margin-bottom: 8px;
    }

    .hero h1 {
        font-size: 2rem;
    }

    .hero p {
        font-size: 0.95rem;
    }

    .features {
        grid-template-columns: 1fr;
        gap: 8px;
        margin: 16px 0 8px;
    }

    .feature-card {
        padding: 12px;
    }

    #page-analyse {
        min-height: 0;
        padding: 12px 12px 24px;
    }

    .topbar {
        padding-right: 0 !important;
    }

    .topbar-title {
        flex: 1 1 100%;
        box-sizing: border-box;
        padding-right: 116px;
        font-size: 1.05rem;
    }

    footer[aria-label="Gradio footer navigation"] {
        top: 10px !important;
        right: 10px !important;
    }

    footer[aria-label="Gradio footer navigation"] button.settings {
        padding: 0.35rem 0.5rem !important;
        font-size: 0.78rem !important;
    }

    #btn-history,
    #btn-retour {
        flex: 1 1 auto;
    }

    .action-row {
        flex-wrap: wrap !important;
    }

    .action-row .primary-btn,
    .action-row .secondary-btn {
        flex: 1 1 100% !important;
        width: 100% !important;
    }

}
"""

# CSS = CSS.replace("__BG_IMAGE__", IMAGE_DATA_URI)


def _format_result(result):
    categorie = result.get("predicted_category", "-")
    confiance = f"{round(result.get('confidence', 0) * 100)} %"

    references = result.get("legal_references", [])
    if references:
        lignes = []
        for ref in references:
            if isinstance(ref, dict):
                article_id = (
                    ref.get("article_id")
                    or ref.get("article")
                    or "Référence"
                )
                categorie_ref = (
                    ref.get("categorie_infraction") or ref.get("code") or ""
                )
                titre = f"- **{article_id}**"
                if categorie_ref:
                    titre += f" — {categorie_ref}"
                lignes.append(titre)
                if ref.get("titre_section"):
                    lignes.append(f"  - Section : {ref['titre_section']}")
                if ref.get("texte_loi"):
                    lignes.append(f"  - Texte : {ref['texte_loi']}")
                if ref.get("peine_principale"):
                    lignes.append(
                        f"  - Peine : {ref['peine_principale']}"
                    )
                amende = ref.get("amende")
                if amende and amende not in {"N/A", "nan", "None"}:
                    lignes.append(f"  - Amende : {amende}")
                if ref.get("type_sanction"):
                    lignes.append(
                        f"  - Type de sanction : {ref['type_sanction']}"
                    )
            else:
                lignes.append(f"- {ref}")
        refs_md = "\n".join(lignes)
    else:
        refs_md = "Aucune référence disponible."

    disclaimer = result.get("disclaimer", "")
    return categorie, confiance, refs_md, disclaimer


def analyser(description, history):
    """Envoie la description à l'API FastAPI et affiche le résultat."""
    description = (description or "").strip()

    if len(description) < MIN_LENGTH:
        raise gr.Error(
            f"La description doit contenir au moins {MIN_LENGTH} caractères."
        )

    try:
        response = requests.post(
            API_URL,
            json={"description": description},
            timeout=30,
        )
    except requests.RequestException as error:
        raise gr.Error(
            "Impossible de contacter le service d'analyse. "
            "Réessayez dans quelques instants."
        ) from error

    if response.status_code == 422:
        raise gr.Error(
            "La description est invalide. Vérifiez sa longueur."
        )
    if response.status_code == 503:
        raise gr.Error(
            "Le modèle n'est pas disponible pour le moment."
        )
    if response.status_code != 200:
        raise gr.Error(
            "Une erreur est survenue pendant l'analyse."
        )

    result = response.json()
    result["description"] = description

    categorie, confiance, refs_md, disclaimer = _format_result(result)

    # Ajout à l'historique de la session
    history = list(history or [])
    entry_value = str(len(history))
    label = (
        description if len(description) <= 48
        else description[:48] + "…"
    )
    history.append(
        {"label": label, "value": entry_value, "result": result}
    )
    choices = [(e["label"], e["value"]) for e in history]

    return (
        categorie,
        confiance,
        refs_md,
        disclaimer,
        gr.update(choices=choices, value=entry_value),
        history,
    )


def selectionner_historique(selection, history):
    """Affiche le résultat d'une recherche précédente sélectionnée."""
    if not selection:
        return gr.update(), "", "", "", ""

    for entry in history or []:
        if str(entry["value"]) == str(selection):
            categorie, confiance, refs_md, disclaimer = _format_result(
                entry["result"]
            )
            return (
                gr.update(value=entry["result"].get("description", "")),
                categorie,
                confiance,
                refs_md,
                disclaimer,
            )

    return gr.update(), "", "", "", ""


def nouvelle_session():
    """Vide le formulaire et les résultats pour repartir de zéro."""
    return "", "", "", "", "", gr.update(value=None)


def extraire_texte(fichier):
    """Extrait le texte d'un fichier PDF, DOCX ou TXT."""
    path = Path(fichier)
    ext = path.suffix.lower()

    if ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        return "\n".join((page.extract_text() or "") for page in reader.pages)

    if ext == ".docx":
        import docx
        document = docx.Document(str(path))
        return "\n".join(p.text for p in document.paragraphs)

    if ext == ".txt":
        return path.read_text(encoding="utf-8", errors="ignore")

    raise ValueError("Format non supporté (PDF, DOCX ou TXT uniquement).")


def importer_document(fichier, history):
    """Lit un document importé, remplit la description et lance l'analyse."""
    vide = (
        gr.update(),
        "",
        "",
        "",
        "",
        gr.update(value=None),
        history,
        "",
    )

    if not fichier:
        return vide

    try:
        texte = extraire_texte(fichier).strip()
    except Exception as error:
        return (
            gr.update(),
            "",
            "",
            "",
            "",
            gr.update(value=None),
            history,
            f"⚠️ Impossible de lire le document : {error}",
        )

    texte = texte[:10000]

    if len(texte) < MIN_LENGTH:
        return (
            gr.update(value=texte),
            "",
            "",
            "",
            "",
            gr.update(value=None),
            history,
            "⚠️ Le document ne contient pas assez de texte pour être analysé.",
        )

    categorie, confiance, refs_md, disclaimer, dropdown, history = analyser(
        texte, history
    )

    return (
        gr.update(value=texte),
        categorie,
        confiance,
        refs_md,
        disclaimer,
        dropdown,
        history,
        "✅ Document importé et analysé.",
    )


def toggle_sidebar(is_open):
    is_open = not is_open
    return gr.update(visible=is_open), gr.update(visible=is_open), is_open


def fermer_sidebar():
    return gr.update(visible=False), gr.update(visible=False), False


def retour_accueil():
    return (
        gr.update(visible=True),
        gr.update(visible=False),
        gr.update(visible=False),
        gr.update(visible=False),
        False,
    )


with gr.Blocks(title="MadaLaw AI") as demo:
    # =====================================================================
    # PAGE D'ACCUEIL
    # =====================================================================
    with gr.Column(visible=True, elem_id="page-accueil") as page_accueil:
        gr.HTML(
            f"""
            <img class="corner-image" src="{IMAGE_DATA_URI}" alt="MadaLaw AI" />
            <div class="hero">
                <h1>MadaLaw AI</h1>
                <p>
                    Décrivez une situation juridique en quelques phrases
                    et obtenez une orientation indicative avec les articles
                    de loi associés.
                </p>
            </div>
            <div class="features">
                <div class="feature-card">
                    <h3>1. Décrivez les faits</h3>
                    <p>Expliquez simplement votre situation.</p>
                </div>
                <div class="feature-card">
                    <h3>2. Obtenez une analyse</h3>
                    <p>Catégorie probable et niveau de confiance.</p>
                </div>
                <div class="feature-card">
                    <h3>3. Consultez les références</h3>
                    <p>Article, texte de loi, peine et amende associés.</p>
                </div>
            </div>
            """
        )

        commencer_button = gr.Button(
            "Commencer →",
            elem_classes=["cta-btn"],
        )

    # =====================================================================
    # PAGE D'ANALYSE
    # =====================================================================
    with gr.Column(visible=False, elem_id="page-analyse") as page_analyse:
        history_state = gr.State([])
        sidebar_state = gr.State(False)

        with gr.Row(elem_classes=["topbar"]):
            gr.HTML(
                f'<div class="topbar-title">'
                f'<img class="topbar-icon" src="{IMAGE_DATA_URI}" alt="balance" />'
                f' MadaLaw AI — Analyse</div>'
            )
            history_button = gr.Button(
                "Historique",
                size="sm",
                elem_id="btn-history",
                elem_classes=["secondary-btn"],
            )
            retour_button = gr.Button(
                "← Accueil",
                size="sm",
                elem_id="btn-retour",
                elem_classes=["secondary-btn"],
            )

        # ---------- Menu latéral : historique ----------
        overlay_historique = gr.Button(
            "",
            visible=False,
            elem_id="sidebar-overlay",
        )

        with gr.Column(visible=False, elem_id="history-sidebar") as sidebar_historique:
            with gr.Row(elem_classes=["sidebar-head"]):
                gr.HTML(
                    '<div class="sidebar-title">Historique des recherches</div>'
                )
            history_dropdown = gr.Radio(
                show_label=False,
                choices=[],
                interactive=True,
                elem_id="history-dropdown",
            )
            gr.HTML(
                '<div class="sidebar-hint">'
                "Sélectionnez une recherche pour afficher son résultat."
                "</div>"
            )

        with gr.Column(elem_classes=["card", "analysis-card"]):
            with gr.Row(elem_classes=["analysis-layout"]):
                with gr.Column(scale=5, elem_classes=["analysis-input"]):
                    with gr.Row(elem_classes=["desc-header"]):
                        gr.HTML(
                            '<div class="desc-label">Description du fait juridique</div>'
                        )
                        fichier_import = gr.UploadButton(
                            "Charger un document",
                            file_types=[".pdf", ".docx", ".txt"],
                            type="filepath",
                            elem_id="btn-upload",
                            elem_classes=["secondary-btn"],
                        )

                    with gr.Row(elem_classes=["upload-row"]):
                        description = gr.Textbox(
                            elem_id="desc-field",
                            show_label=False,
                            placeholder=(
                                "Expliquez votre situation "
                                f"(minimum {MIN_LENGTH} caractères)..."
                            ),
                            lines=6,
                            max_length=10000,
                        )

                    statut_import = gr.Markdown("")

                    gr.Examples(
                        examples=EXAMPLES,
                        inputs=description,
                        label="Exemples (cliquez pour remplir)",
                    )

                    with gr.Row(elem_classes=["action-row"]):
                        analyser_button = gr.Button(
                            "Analyser",
                            variant="primary",
                            elem_classes=["primary-btn"],
                        )
                        nouvelle_button = gr.Button(
                            "↻ Nouvelle session",
                            elem_classes=["secondary-btn"],
                        )

                with gr.Column(
                    scale=6,
                    elem_classes=["analysis-result", "result-box"],
                ):
                    categorie = gr.Textbox(
                        elem_id="cat-field",
                        label="Catégorie prédite",
                        interactive=False,
                    )
                    confiance = gr.Textbox(
                        elem_id="conf-field",
                        label="Confiance",
                        interactive=False,
                    )
                    references = gr.Markdown(label="Références juridiques")
                    disclaimer = gr.Markdown()

    # --- Navigation entre les pages ---
    commencer_button.click(
        fn=lambda: (gr.update(visible=False), gr.update(visible=True)),
        inputs=None,
        outputs=[page_accueil, page_analyse],
    )
    retour_button.click(
        fn=retour_accueil,
        inputs=None,
        outputs=[
            page_accueil,
            page_analyse,
            sidebar_historique,
            overlay_historique,
            sidebar_state,
        ],
    )
    nouvelle_button.click(
        fn=nouvelle_session,
        inputs=None,
        outputs=[
            description,
            categorie,
            confiance,
            references,
            disclaimer,
            history_dropdown,
        ],
    )

    # --- Historique (menu latéral) ---
    history_button.click(
        fn=toggle_sidebar,
        inputs=[sidebar_state],
        outputs=[sidebar_historique, overlay_historique, sidebar_state],
    )
    overlay_historique.click(
        fn=fermer_sidebar,
        inputs=None,
        outputs=[sidebar_historique, overlay_historique, sidebar_state],
    )
    history_dropdown.change(
        fn=selectionner_historique,
        inputs=[history_dropdown, history_state],
        outputs=[description, categorie, confiance, references, disclaimer],
    )

    # --- Import de document ---
    fichier_import.upload(
        fn=importer_document,
        inputs=[fichier_import, history_state],
        outputs=[
            description,
            categorie,
            confiance,
            references,
            disclaimer,
            history_dropdown,
            history_state,
            statut_import,
        ],
    )

    # --- Analyse ---
    analyser_button.click(
        fn=analyser,
        inputs=[description, history_state],
        outputs=[
            categorie,
            confiance,
            references,
            disclaimer,
            history_dropdown,
            history_state,
        ],
    )
    description.submit(
        fn=analyser,
        inputs=[description, history_state],
        outputs=[
            categorie,
            confiance,
            references,
            disclaimer,
            history_dropdown,
            history_state,
        ],
    )


if __name__ == "__main__":
    # L'interface sera accessible sur http://127.0.0.1:7860
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        theme=gr.themes.Soft(),
        css=CSS,
    )
