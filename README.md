---
title: MadaLaw AI
emoji: ⚖️
colorFrom: yellow
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
short_description: Aide indicative à la qualification juridique
---

# MadaLaw AI

Application d'aide à la qualification juridique : l'utilisateur décrit une
situation, le modèle propose une catégorie d'infraction et les articles
associés issus du corpus de démonstration.

> Les résultats sont indicatifs et ne constituent pas un avis juridique.
> Les références doivent être vérifiées dans les textes officiels en vigueur.

## Utilisation

- Interface : `/`
- Santé de l'API : `GET /api/v1/health`
- Prédiction : `POST /api/v1/predict`
- Documentation FastAPI : `/docs`

## Lancement local avec Docker

L'image expose le port `7860` (port par défaut de Hugging Face Spaces).

```bash
docker build -t madalaw-ai .
docker run --rm -p 8000:7860 madalaw-ai
```

L'interface est alors disponible sur <http://localhost:8000/>.

## Tests

```bash
python -m pytest -v
```
