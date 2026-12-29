"""Convertit faits.txt (cas synthétiques) en cas.csv."""
import pandas as pd

lignes = open("data/raw/faits.txt", encoding="utf-8").read().splitlines()
rows = [{"faits": f.strip(), "articles": f"Art. {num}", "source": "synthetique"}
        for num, bloc in (l.split("|") for l in lignes) for f in bloc.split(";") if f.strip()]
pd.DataFrame(rows).to_csv("data/raw/cas.csv", index=False)
print(len(rows), "cas")
