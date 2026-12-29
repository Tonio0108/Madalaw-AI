import base64
import os
from pathlib import Path

import gradio as gr
import requests

API_URL = os.environ.get(
    "MADALAW_API_URL",
    "http://127.0.0.1:8000/api/v1/predict",
)
MIN_LENGTH = 20

# ---------------------------------------------------------------------------
# Exemples de faits juridiques affichés dans l'interface.
# Tu peux les modifier / en ajouter librement.
# ---------------------------------------------------------------------------
EXAMPLES = [
    "Mon employeur ne m'a pas payé mon salaire depuis trois mois malgré mes relances répétées.",
    "Mon voisin a construit un mur qui empiète sur ma parcelle sans mon autorisation.",
    "J'ai signé un contrat de location mais le propriétaire refuse de me rembourser la caution.",
    "Un client a acheté un produit chez moi et refuse de payer la facture depuis six mois.",
    "Mon conjoint et moi souhaitons divorcer à l'amiable et partager nos biens.",
]

# ---------------------------------------------------------------------------
# Styles personnalisés (fond, cartes, typographie).
# Le fond utilise l'image interfacegradio/image/balance.jpg.
# Pour changer d'image : remplace le fichier balance.jpg
# (ou modifie IMAGE_PATH ci-dessous).
# ---------------------------------------------------------------------------
IMAGE_PATH = Path(__file__).parent / "image" / "balance.avif"
IMAGE_DATA_URI = (
    "data:image/avif;base64,"
    + base64.b64encode(IMAGE_PATH.read_bytes()).decode("ascii")
)

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body {
    margin: 0 !important;
    overflow: hidden !important;
}

body {
    background: #ffffff !important;
    color: #3d2b1f !important;
}

.gradio-container {
    max-width: 100% !important;
    width: 100% !important;
    margin: 0 !important;
    padding: 0 !important;
    font-family: 'Inter', system-ui, sans-serif !important;
    background:
        radial-gradient(circle at 92% 8%, rgba(245, 211, 138, 0.28), transparent 42%),
        radial-gradient(circle at 4% 92%, rgba(232, 205, 176, 0.28), transparent 42%),
        #ffffff !important;
    background-attachment: fixed !important;
    min-height: 100vh !important;
    border-radius: 0 !important;
}

.gradio-container .contain,
.gradio-container .main {
    padding: 0 !important;
    max-width: 100% !important;
}

/* ---------- Page d'accueil (plein écran) ---------- */
#page-accueil {
    height: 100vh;
    min-height: 0;
    overflow: hidden;
    margin-left: 32vw;
    width: 68vw;
    display: flex;
    flex-direction: column;
    align-items: stretch;
    justify-content: center;
    padding: 24px 48px;
    box-sizing: border-box;
}

.hero {
    position: relative;
    z-index: 2;
    text-align: left;
    padding: 0;
    color: #3d2b1f;
}

.hero h1 {
    font-size: 2.8rem;
    font-weight: 800;
    margin: 0 0 10px;
    background: linear-gradient(90deg, #5c3a21, #a86b2d, #e0a800);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}

.hero p {
    color: #6b5545;
    font-size: 1.05rem;
    max-width: 640px;
    margin: 0;
    line-height: 1.6;
    text-align: left;
}

.features {
    position: relative;
    z-index: 2;
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 14px;
    margin: 24px 0 18px;
}

.feature-card {
    background: #ffffff;
    border: none;
    border-radius: 0;
    padding: 18px;
    text-align: left;
    color: #3d2b1f;
    box-shadow: 0 4px 14px rgba(92, 58, 33, 0.08);
}

.feature-card .icon {
    color: #b8860b;
    margin-bottom: 12px;
    line-height: 0;
}

.feature-card h3 {
    margin: 0 0 6px;
    font-size: 1rem;
    color: #5c3a21;
    text-align: left;
}

.feature-card p {
    margin: 0;
    font-size: 0.9rem;
    color: #8a7361;
    line-height: 1.5;
    text-align: left;
}

@media (max-width: 760px) {
    .features { grid-template-columns: 1fr; }
    .hero h1 { font-size: 2.2rem; }
}

/* ---------- Page d'analyse ---------- */
#page-analyse {
    overflow-y: auto;
    max-height: 100vh;
    max-width: 1100px;
    margin: 0 auto;
    padding: 10px 24px 8px;
    box-sizing: border-box;
}

.topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 8px;
    color: #5c3a21;
}

.topbar-title {
    font-size: 1.25rem;
    font-weight: 700;
    color: #5c3a21;
    display: flex;
    align-items: center;
    gap: 8px;
}

.topbar-icon {
    width: 22px;
    height: 22px;
    object-fit: contain;
    display: inline-block;
}

.card {
    background: transparent !important;
    border: none !important;
    border-radius: 0 !important;
    padding: 12px !important;
    box-shadow: 0 4px 14px rgba(92, 58, 33, 0.10) !important;
}

.card label,
.card .label-wrap,
.card span[data-testid="block-info"] {
    color: #000000 !important;
    background: #ffffff !important;
    border-radius: 0 !important;
    padding: 3px 8px !important;
    display: inline-block !important;
}

.card label {
    font-weight: 700 !important;
}

.card textarea,
.card input {
    background: #f3f4f6 !important;
    color: #1f2937 !important;
    border: none !important;
    border-radius: 0 !important;
    outline: none !important;
    box-shadow: none !important;
}

.card textarea:focus,
.card input:focus {
    outline: none !important;
    box-shadow: inset 0 2px 6px rgba(15, 23, 42, 0.12) !important;
    border: none !important;
}

#desc-field textarea,
#cat-field textarea,
#conf-field textarea {
    background: #f3f4f6 !important;
    color: #1f2937 !important;
    box-shadow: inset 0 2px 6px rgba(15, 23, 42, 0.16) !important;
}

.result-box textarea,
.result-box input {
    background: #e5e7eb !important;
    color: #1f2937 !important;
    border: none !important;
    font-weight: 600;
    box-shadow: inset 0 2px 6px rgba(15, 23, 42, 0.12) !important;
}

.result-box .markdown {
    color: #3d2b1f !important;
}

.gradio-container .markdown p,
.gradio-container .markdown li {
    color: #3d2b1f !important;
}

.gr-examples {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
}

.gradio-container textarea,
.gradio-container input {
    outline: none !important;
}

.primary-btn {
    background: #16a34a !important;
    border: none !important;
    color: #fff !important;
    font-weight: 700 !important;
    border-radius: 0 !important;
    height: auto !important;
    min-height: 0 !important;
    padding: 0.3rem 1rem !important;
    font-size: 0.9rem !important;
    line-height: 1.2 !important;
    box-shadow: 0 6px 18px rgba(22, 163, 74, 0.3) !important;
    transition: transform 0.15s ease, box-shadow 0.15s ease, background 0.15s ease !important;
}

.primary-btn:hover {
    background: #15803d !important;
    transform: translateY(-1px);
    box-shadow: 0 10px 24px rgba(22, 163, 74, 0.45) !important;
}

.secondary-btn {
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: #5c3a21 !important;
    border-radius: 0 !important;
    width: auto !important;
    min-width: 0 !important;
    height: auto !important;
    min-height: 0 !important;
    padding: 0.15rem 0.9rem !important;
    font-size: 0.85rem !important;
    line-height: 1.1 !important;
    margin: 0 !important;
}

#btn-retour {
    position: fixed !important;
    top: 22px !important;
    right: 16px !important;
    width: auto !important;
    z-index: 30 !important;
}

.action-row {
    gap: 8px !important;
    align-items: center !important;
    padding: 0 !important;
}

.action-row .primary-btn,
.action-row .secondary-btn {
    flex: 1 1 0 !important;
    width: 0 !important;
    min-width: 0 !important;
    height: 42px !important;
    min-height: 42px !important;
    padding: 0.3rem 0.9rem !important;
    box-sizing: border-box !important;
    margin-left: 0 !important;
}

.action-row .secondary-btn {
    background: #ffffff !important;
    border: 1px solid #8b5e3c !important;
    color: #5c3a21 !important;
}

.action-row .secondary-btn:hover {
    background: #8b5e3c !important;
    color: #ffffff !important;
}

.secondary-btn:hover {
    background: transparent !important;
    color: #dc2626 !important;
    border: none !important;
    box-shadow: none !important;
}

.back-row {
    justify-content: flex-end !important;
    padding: 0 !important;
    margin-bottom: 4px !important;
    min-height: 0 !important;
}

.cta-btn {
    align-self: flex-end;
    width: auto !important;
    min-width: 0 !important;
    background: #ffffff !important;
    border: 1px solid #8b5e3c !important;
    border-radius: 4px !important;
    color: #5c3a21 !important;
    font-weight: 700 !important;
    font-size: 0.85rem !important;
    padding: 0.35rem 0.9rem !important;
    box-shadow: 0 4px 12px rgba(92, 58, 33, 0.16) !important;
    transition: background 0.15s ease, color 0.15s ease, box-shadow 0.15s ease !important;
}

.cta-btn:hover {
    background: linear-gradient(90deg, #8b5e3c, #e0a800) !important;
    border-color: #8b5e3c !important;
    color: #ffffff !important;
    box-shadow: 0 8px 22px rgba(92, 58, 33, 0.3) !important;
}

.footer-note {
    position: fixed;
    left: auto;
    right: 16px;
    bottom: 10px;
    z-index: 20;
    text-align: right;
    color: #a08c78;
    font-size: 0.8rem;
    margin: 0;
    pointer-events: none;
}

/* ---------- Blobs décoratifs (fond accueil) ---------- */
.blobs {
    position: fixed;
    inset: 0;
    z-index: 0;
    pointer-events: none;
    overflow: hidden;
}

.blob {
    position: absolute;
    border-radius: 50%;
    filter: blur(80px);
    opacity: 0.45;
}

.blob-1 {
    width: 420px;
    height: 420px;
    background: #f5d38a;
    top: -90px;
    right: 6%;
}

.blob-2 {
    width: 360px;
    height: 360px;
    background: #e8cdb0;
    bottom: -70px;
    right: 28%;
}

.blob-3 {
    width: 280px;
    height: 280px;
    background: #f7e7c4;
    top: 32%;
    right: 48%;
}

#page-accueil > * {
    position: relative;
    z-index: 2;
}

/* ---------- Image décorative : panneau gauche plein écran ---------- */
.corner-image {
    position: fixed;
    left: 0;
    top: 0;
    width: 32vw;
    height: 100vh;
    background: #ffffff;
    object-fit: contain;
    object-position: center;
    border-radius: 0;
    z-index: 10;
}

@media (max-width: 760px) {
    #page-accueil {
        margin-left: 0;
        width: 100%;
        height: auto;
        padding-top: 240px;
    }
    .corner-image {
        width: 100vw;
        height: 220px;
    }
    .footer-note {
        right: 8px;
        text-align: right;
    }
}

/* ---------- Démo : mise en valeur + historique ---------- */
#page-analyse {
    min-height: calc(100vh - 40px);
    padding: 10px 24px 8px;
}

#page-analyse .card {
    background: #ffffff !important;
    box-shadow: 0 10px 28px rgba(92, 58, 33, 0.12) !important;
    padding: 12px !important;
    transition: box-shadow 0.2s ease;
}

.topbar {
    justify-content: flex-start !important;
    gap: 12px !important;
    margin-bottom: 8px !important;
}

.topbar-title {
    font-size: 1.35rem !important;
}

#btn-history {
    position: fixed !important;
    top: 22px !important;
    right: 105px !important;
    width: auto !important;
    z-index: 30 !important;
}

#sidebar-overlay {
    position: fixed !important;
    inset: 0 !important;
    width: 100vw !important;
    height: 100vh !important;
    padding: 0 !important;
    margin: 0 !important;
    border: none !important;
    border-radius: 0 !important;
    background: rgba(60, 40, 20, 0.18) !important;
    z-index: 45 !important;
    min-width: 0 !important;
    box-shadow: none !important;
}

#history-sidebar {
    position: fixed !important;
    left: 0 !important;
    top: 0 !important;
    width: 320px !important;
    max-width: 85vw !important;
    height: 100vh !important;
    background: #ffffff !important;
    box-shadow: 6px 0 24px rgba(92, 58, 33, 0.18) !important;
    padding: 18px 16px !important;
    box-sizing: border-box !important;
    z-index: 50 !important;
    overflow-y: auto !important;
    animation: slideInLeft 0.25s ease !important;
    display: flex !important;
    flex-direction: column !important;
    gap: 12px !important;
}

@keyframes slideInLeft {
    from { transform: translateX(-100%); opacity: 0.5; }
    to   { transform: translateX(0); opacity: 1; }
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
    color: #000000 !important;
    background: #f9f3ea !important;
    padding: 8px 10px !important;
    margin: 0 !important;
    width: 100% !important;
    cursor: pointer !important;
    border-radius: 0 !important;
    text-align: left !important;
    transition: background 0.15s ease;
}

#history-dropdown label:hover {
    background: #f0e2cd !important;
}

.desc-header {
    align-items: center !important;
    justify-content: flex-start !important;
    gap: 8px !important;
    padding: 0 !important;
    min-height: 0 !important;
    margin: 0 0 4px !important;
}

#desc-field {
    margin-top: 0 !important;
}

.desc-label {
    font-weight: 700;
    font-size: 0.95rem;
    color: #000000;
    background: #ffffff;
    padding: 3px 8px;
    white-space: nowrap;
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
    width: 145px !important;
    max-width: 145px !important;
    min-width: 145px !important;
    height: auto !important;
    min-height: 0 !important;
    background: #f9f3ea !important;
    border: 1px solid #d9c3a5 !important;
    border-radius: 4px !important;
    padding: 0.14rem 0.55rem !important;
    font-size: 0.78rem !important;
    font-weight: 600 !important;
    line-height: 1.1 !important;
    box-shadow: 0 3px 10px rgba(92, 58, 33, 0.12) !important;
    color: #5c3a21 !important;
    margin: 0 !important;
    transition: background 0.15s ease, color 0.15s ease, box-shadow 0.15s ease !important;
}

#btn-upload button::before {
    content: "";
    display: inline-block;
    width: 16px;
    height: 16px;
    margin-right: 6px;
    vertical-align: -3px;
    background-color: currentColor;
    -webkit-mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z'/%3E%3Cpolyline points='14 2 14 8 20 8'/%3E%3Cline x1='8' y1='13' x2='16' y2='13'/%3E%3Cline x1='8' y1='17' x2='13' y2='17'/%3E%3C/svg%3E") center / contain no-repeat;
    mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z'/%3E%3Cpolyline points='14 2 14 8 20 8'/%3E%3Cline x1='8' y1='13' x2='16' y2='13'/%3E%3Cline x1='8' y1='17' x2='13' y2='17'/%3E%3C/svg%3E") center / contain no-repeat;
}

#btn-upload:hover,
#btn-upload button:hover {
    background: #8b5e3c !important;
    border-color: #8b5e3c !important;
    box-shadow: 0 6px 16px rgba(92, 58, 33, 0.25) !important;
    color: #ffffff !important;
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
            <div class="blobs">
                <span class="blob blob-1"></span>
                <span class="blob blob-2"></span>
                <span class="blob blob-3"></span>
            </div>
            <div class="hero">
                <h1>MadaLaw AI</h1>
                <p>
                    Décrivez votre situation juridique en quelques phrases
                    et obtenez une orientation claire avec les références
                    légales correspondantes.
                </p>
            </div>
            <div class="features">
                <div class="feature-card">
                    <div class="icon">
                        <svg viewBox="0 0 24 24" width="34" height="34" fill="none"
                             stroke="currentColor" stroke-width="1.8"
                             stroke-linecap="round" stroke-linejoin="round">
                            <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
                            <polyline points="14 2 14 8 20 8"/>
                            <line x1="8" y1="13" x2="16" y2="13"/>
                            <line x1="8" y1="17" x2="13" y2="17"/>
                        </svg>
                    </div>
                    <h3>Décrivez votre cas</h3>
                    <p>Expliquez les faits simplement, comme vous les vivez.</p>
                </div>
                <div class="feature-card">
                    <div class="icon">
                        <svg viewBox="0 0 24 24" width="34" height="34" fill="none"
                             stroke="currentColor" stroke-width="1.8"
                             stroke-linecap="round" stroke-linejoin="round">
                            <rect x="4" y="4" width="16" height="16" rx="2"/>
                            <rect x="9" y="9" width="6" height="6"/>
                            <line x1="9" y1="1" x2="9" y2="4"/>
                            <line x1="15" y1="1" x2="15" y2="4"/>
                            <line x1="9" y1="20" x2="9" y2="23"/>
                            <line x1="15" y1="20" x2="15" y2="23"/>
                            <line x1="20" y1="9" x2="23" y2="9"/>
                            <line x1="20" y1="15" x2="23" y2="15"/>
                            <line x1="1" y1="9" x2="4" y2="9"/>
                            <line x1="1" y1="15" x2="4" y2="15"/>
                        </svg>
                    </div>
                    <h3>Analyse automatique</h3>
                    <p>Le modèle identifie la catégorie juridique du litige.</p>
                </div>
                <div class="feature-card">
                    <div class="icon">
                        <svg viewBox="0 0 24 24" width="34" height="34" fill="none"
                             stroke="currentColor" stroke-width="1.8"
                             stroke-linecap="round" stroke-linejoin="round">
                            <path d="M2 3h6a4 4 0 0 1 4 4v14a3 3 0 0 0-3-3H2z"/>
                            <path d="M22 3h-6a4 4 0 0 0-4 4v14a3 3 0 0 1 3-3h7z"/>
                        </svg>
                    </div>
                    <h3>Références légales</h3>
                    <p>Obtenez les articles de loi associés et leur niveau de confiance.</p>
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

        with gr.Row():
            with gr.Column(scale=3, elem_classes=["card"]):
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
                        lines=13,
                        max_length=10000,
                    )

                statut_import = gr.Markdown("")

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

            with gr.Column(scale=2):
                with gr.Column(elem_classes=["card", "result-box"]):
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

        gr.Examples(
            examples=EXAMPLES,
            inputs=description,
            label="Exemples (cliquez pour remplir)",
        )

    gr.HTML(
        '<div class="footer-note">'
        "MadaLaw AI — projet académique • Interface de démonstration"
        "</div>"
    )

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
