import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline, make_union
from sklearn.preprocessing import MultiLabelBinarizer

params = yaml.safe_load(Path("params.yaml").read_text())
data, hp = params["data"], params["model"]

# Colonnes : faits, articles (séparés par ";"), source ("reel" ou "synthetique")
df = pd.read_csv(data["cases"], dtype=str).dropna().drop_duplicates("faits")
labels = df["articles"].map(lambda s: [a.strip() for a in s.split(";")])
mlb = MultiLabelBinarizer()
Y = mlb.fit_transform(labels)

# Test sur les cas réels s'il y en a ; sinon sur des synthétiques (score optimiste)
reel = np.flatnonzero(df["source"] == "reel")
autres = np.flatnonzero(df["source"] != "reel")
if len(reel):
    i_train, i_test = train_test_split(
        reel, test_size=data["test_size"], random_state=data["random_state"])
    i_train = np.concatenate([i_train, autres])
    nom_score = "rappel_top3_reel"
else:
    i_train, i_test = train_test_split(
        autres, test_size=data["test_size"], random_state=data["random_state"],
        stratify=df["articles"].iloc[autres])
    nom_score = "rappel_top3_synthetique"

X = df["faits"].to_numpy()

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("loi-penale")
with mlflow.start_run():
    features = make_union(
        TfidfVectorizer(strip_accents="unicode", ngram_range=(1, 2), sublinear_tf=True),
        TfidfVectorizer(strip_accents="unicode", analyzer="char_wb",
                        ngram_range=(3, 5), sublinear_tf=True))
    clf = Pipeline([("tfidf", features), ("reg", OneVsRestClassifier(LogisticRegression(
        C=hp["C"], class_weight="balanced", max_iter=2000)))])
    clf.fit(X[i_train], Y[i_train])

    top3 = np.argsort(clf.predict_proba(X[i_test]), axis=1)[:, ::-1][:, :3]
    metrics = {nom_score: float(np.mean(
        [Y[i, t].sum() / Y[i].sum() for i, t in zip(i_test, top3)]))}

    Path("models").mkdir(exist_ok=True)
    joblib.dump({"clf": clf, "labels": mlb.classes_,
                 "articles": pd.read_csv(data["articles"]).set_index("article_id")},
                "models/model.pkl")
    Path("metrics.json").write_text(json.dumps(metrics, indent=2))
    mlflow.log_params(hp)
    mlflow.log_metrics(metrics)
    mlflow.log_artifact("models/model.pkl")

print(metrics)