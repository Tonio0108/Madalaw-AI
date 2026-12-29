# MadaLaw AI

Application d'aide à la qualification juridique : l'utilisateur décrit une
situation, le modèle propose une catégorie d'infraction et les articles
associés issus du corpus de démonstration.

> Les résultats sont indicatifs et ne constituent pas un avis juridique.
> Les références doivent être vérifiées dans les textes officiels en vigueur.

## Fonctionnalités

- Interface web Gradio responsive montée sur `/` (analyse, import de documents
  PDF/DOCX/TXT, historique de session).
- API FastAPI sous `/api/v1` :
  - `GET /api/v1/health` : état du service et du modèle ;
  - `POST /api/v1/predict` : prédiction à partir d'une description ;
  - `/docs` : documentation interactive.

## Lancement local avec Docker

L'image écoute sur le port défini par la variable `PORT` (`7860` par défaut).

```bash
docker build -t madalaw-ai .
docker run --rm -p 8000:7860 madalaw-ai
```

L'interface est disponible sur <http://localhost:8000/>.

## Déploiement Render

Le service est décrit dans `render.yaml` :

- runtime Docker, plan `free`, région `frankfurt` ;
- branche déployée : `main` ;
- health check : `/api/v1/health` ;
- `autoDeployTrigger: checksPass` : Render ne redéploie qu'après le succès de
  la CI GitHub Actions (`.github/workflows/ci.yml`).

Sur Render, `PORT` est fourni automatiquement (`10000` par défaut) et utilisé
par le serveur comme par l'interface. Après création ou mise à jour du
Blueprint, vérifier dans **Settings → Build & Deploy** que **Auto-Deploy** est
bien réglé sur **After CI Checks Pass**.

Note : sur l'offre gratuite, le service s'endort après une période
d'inactivité ; la première requête suivante peut prendre quelques dizaines de
secondes (cold start).

## Monitoring Evidently

Chaque prédiction réussie émet un événement JSON dans les logs
(`PREDICTION_EVENT`) avec la catégorie prédite, la confiance, l'article
associé, la longueur du texte, le nombre de mots et la latence. Le texte
juridique brut n'est **pas** journalisé par défaut.

Variables d'environnement optionnelles :

- `MADALAW_PREDICTION_LOG=/chemin/predictions.jsonl` : enregistre aussi les
  événements dans un fichier JSONL (utile en local ou sur un volume
  persistant) ;
- `MADALAW_PREDICTION_LOG_TEXT=1` : ajoute le texte brut dans l'événement
  (à réserver au débogage / à un stockage sécurisé).

Le rapport de dérive Evidently compare le corpus de référence
(`models/Training/data/raw/cas.csv`) aux prédictions observées :

```bash
pip install -r requirements-docker.txt -r requirements-monitoring.txt
python monitoring/evidently_report.py \
  --current monitoring/predictions.jsonl
```

Options principales : `--reference`, `--current` (CSV ou JSONL),
`--output` (HTML, défaut `monitoring/reports/drift_report.html`),
`--summary` (JSON, défaut `monitoring/reports/drift_summary.json`) et
`--no-text` pour exclure le texte brut de l'analyse. Sans descriptions
stockées, l'analyse porte automatiquement sur les métriques numériques et
catégorielles (confiance, longueur, catégorie, article).

### UI Evidently (self-hosted, local)

Pour visualiser les runs dans le dashboard Evidently, enregistre le snapshot
dans un workspace local puis lance l'UI :

```bash
python monitoring/evidently_report.py \
  --current monitoring/predictions.jsonl \
  --workspace monitoring/workspace

evidently ui --workspace monitoring/workspace
```

L'interface est ensuite disponible sur <http://localhost:8000> (port par
défaut Evidently).

Sur Render Free, le système de fichiers est éphémère : les fichiers
`monitoring/` ne sont pas inclus dans l'image Docker et les événements
doivent être collectés depuis les logs Render ou un stockage externe pour
être analysés hors ligne.

## Tests

```bash
pip install -r requirements-ci.txt
python -m pytest -v
```

La CI GitHub Actions installe `requirements-ci.txt` (qui inclut Evidently) et
lance la suite sur chaque push et pull request vers `main` et `develop`. Elle
inclut un smoke test qui charge le modèle réel
(`models/Training/model.pkl`) et le mapping (`models/label_mapping.json`).
