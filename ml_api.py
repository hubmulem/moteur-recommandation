
from flask import Flask, request, jsonify, render_template
import joblib
import pandas as pd

app = Flask(__name__)

# Charger le modèle et les encodeurs
model = joblib.load("modele_recommandation.pkl")
le_profession = joblib.load("encoder_profession.pkl")
le_categorie = joblib.load("encoder_categorie.pkl")
le_produit = joblib.load("encoder_produit.pkl")


def normalize(text):
    return text.strip().capitalize()


# =========================
# PAGE WEB PRINCIPALE
# =========================
@app.route("/")
def home():
    return render_template("index.html")


# =========================
# API JSON (Postman)
# =========================
@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    result = process_prediction(data)
    return jsonify({"top_3_recommandations": result})


# =========================
# ROUTE WEB (FORMULAIRE)
# =========================
@app.route("/predict_web", methods=["POST"])
def predict_web():
    data = request.form.to_dict()

    # Convertir types numériques
    for key in data:
        try:
            data[key] = float(data[key])
        except:
            pass

    result = process_prediction(data)

    return render_template("index.html", recommendations=result)


# =========================
# LOGIQUE METIER ML
# =========================
def process_prediction(data):

    profession_input = normalize(data["profession"])
    categorie_input = normalize(data["categorie_depense_dominante"])

    profession = le_profession.transform([profession_input])[0]
    categorie = le_categorie.transform([categorie_input])[0]

    X = [[
        data["age"],
        profession,
        data["revenu_mensuel"],
        data["solde_moyen"],
        data["nb_transactions"],
        data["depenses_mensuelles"],
        data["nb_connexions"],
        data["anciennete_annees"],
        data["nb_produits_possedes"],
        data["clic_credit"],
        data["clic_epargne"],
        data["clic_carte"],
        data["decouvert_frequent"],
        data["virement_regulier"],
        data["gros_montant_recu"],
        categorie
    ]]

    proba = model.predict_proba(X)[0]
    top3_indices = proba.argsort()[-3:][::-1]

    top3_produits = [
        {
            "produit": le_produit.inverse_transform([i])[0],
            "score": round(float(proba[i]), 3)
        }
        for i in top3_indices
    ]

    return top3_produits


if __name__ == "__main__":
    app.run(port=5000)
