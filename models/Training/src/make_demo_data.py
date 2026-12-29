"""Données FICTIVES (faux identifiants d'articles), pour tester le pipeline."""
from pathlib import Path

import pandas as pd

demo = {
    "DEMO_VOL": ("Soustraction frauduleuse de la chose d'autrui", "a pris {} sans autorisation"),
    "DEMO_COUPS": ("Coups et blessures volontaires", "a frappé et blessé une personne près de {}"),
    "DEMO_ESCROQ": ("Escroquerie par manoeuvres frauduleuses", "a obtenu {} en mentant sur son identité"),
}
objets = ["un téléphone", "une moto", "de l'argent", "un zébu", "un sac", "du riz"]
Path("data/raw").mkdir(parents=True, exist_ok=True)
pd.DataFrame([{"article": k, "texte": v[0]} for k, v in demo.items()]).to_csv(
    "data/raw/articles.csv", index=False)
pd.DataFrame([{"faits": f"Le {qui} " + v[1].format(o), "articles": k}
              for k, v in demo.items() for o in objets
              for qui in ["suspect", "voisin"]]).to_csv("data/raw/cas.csv", index=False)
