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

### Stockage persistant Backblaze B2 (S3 compatible)

Sur Render Free, le disque du conteneur est éphémère. Pour conserver les
événements de prédiction, le service écrit dans un bucket **Backblaze B2
privé** (offre gratuite 10 Go, sans carte bancaire) via l'API S3.

Variables d'environnement à définir sur Render (ne jamais commiter les clés) :

- `MADALAW_S3_ENDPOINT_URL=https://s3.<region>.backblazeb2.com`
- `MADALAW_S3_KEY_ID=<keyID>`
- `MADALAW_S3_APP_KEY=<applicationKey>`
- `MADALAW_S3_BUCKET=<nom-du-bucket>`
- `MADALAW_S3_REGION=<region>` (optionnel, déduit de l'endpoint)
- `MADALAW_S3_PREFIX=madalaw` (optionnel, préfixe des objets)

Chaque prédiction est stockée comme un objet JSON dans
`s3://<bucket>/<prefix>/predictions/AAAA-MM-JJ/...json` (sans texte juridique
brut par défaut). Créer une clé d'application B2 limitée au bucket, en
lecture/écriture, et garder le bucket privé.

### Page de monitoring en ligne

Une fois `MADALAW_S3_*` configuré (ou en local avec
`MADALAW_PREDICTION_LOG`), le même service Render expose :

- `GET /monitoring` : page de synthèse (source, dérive détectée, colonnes,
  bouton « Générer le rapport ») ;
- `GET /monitoring/report.html` : rapport Evidently complet (HTML) ;
- `GET /api/v1/monitoring/summary` : dernier résumé JSON ;
- `POST /api/v1/monitoring/refresh` : régénère le rapport depuis les
  événements stockés.

Le rapport compare le corpus de référence
(`models/Training/data/raw/cas.csv`, embarqué dans l'image Docker) aux
prédictions observées. Les rapports générés sont écrits dans
`MADALAW_REPORT_DIR` (par défaut `/tmp/madalaw-monitoring`) et restent
éphémères : ils peuvent être régénérés à tout moment depuis B2.

En ligne de commande, le même script peut générer un rapport ou un workspace
Evidently local :

```bash
pip install -r requirements-docker.txt -r requirements-monitoring.txt
python monitoring/evidently_report.py \
  --current monitoring/predictions.jsonl

# UI Evidently locale avec historique de runs
python monitoring/evidently_report.py \
  --current monitoring/predictions.jsonl \
  --workspace monitoring/workspace
evidently ui --workspace monitoring/workspace   # http://localhost:8000
```

Options principales : `--reference`, `--current` (CSV ou JSONL),
`--output` (HTML, défaut `monitoring/reports/drift_report.html`),
`--summary` (JSON, défaut `monitoring/reports/drift_summary.json`),
`--workspace` et `--no-text` pour exclure le texte brut de l'analyse. Sans
descriptions stockées, l'analyse porte sur les métriques numériques et
catégorielles (confiance, longueur, catégorie, article).

## Tests

```bash
pip install -r requirements-ci.txt
python -m pytest -v
```

La CI GitHub Actions installe `requirements-ci.txt` (qui inclut Evidently) et
lance la suite sur chaque push et pull request vers `main` et `develop`. Elle
inclut un smoke test qui charge le modèle réel
(`models/Training/model.pkl`) et le mapping (`models/label_mapping.json`).
