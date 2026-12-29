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
- branche déployée : `develop` ;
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

## Tests

```bash
pip install -r requirements-ci.txt
python -m pytest -v
```

La CI GitHub Actions installe `requirements-ci.txt` et lance la suite sur
chaque push et pull request vers `main` et `develop`. Elle inclut un smoke
test qui charge le modèle réel (`models/Training/model.pkl`) et le mapping
(`models/label_mapping.json`).
