import sys

import joblib

m = joblib.load("models/model.pkl")
faits = " ".join(sys.argv[1:]) or input("Faits : ")
proba = m["clf"].predict_proba([faits])[0]
for i in proba.argsort()[::-1][:3]:
    a = m["articles"].loc[m["labels"][i]]
    print(f"{m['labels'][i]} - {a['categorie_infraction']} (score={proba[i]:.2f})")
    print(f"   Peine : {a['peine_principale']} | Amende : {a['amende']}")