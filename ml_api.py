

from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

# Charger le modèle et les encodeurs
model = joblib.load("modele_recommandation.pkl")
le_profession = joblib.load("encoder_profession.pkl")
le_categorie = joblib.load("encoder_categorie.pkl")
le_produit = joblib.load("encoder_produit.pkl")


def normalize(text):
    """Normaliser le texte : enlever les espaces et capitaliser la première lettre"""
    return text.strip().capitalize()


@app.route("/predict", methods=["POST"])
def predict():
    data = request.json

    # Encoder les champs texte
    profession_input = normalize(data["profession"])
    categorie_input = normalize(data["categorie_depense_dominante"])

    profession = le_profession.transform([profession_input])[0]
    categorie = le_categorie.transform([categorie_input])[0]

    # Construire le vecteur d'entrée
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

      # 🔥 ICI LE CHANGEMENT IMPORTANT
    proba = model.predict_proba(X)[0]

    # Trier les probabilités décroissantes
    top3_indices = proba.argsort()[-3:][::-1]

    top3_produits = [
        {
            "produit": le_produit.inverse_transform([i])[0],
            "score": float(proba[i])
        }
        for i in top3_indices
    ]

    return jsonify({"top_3_recommandations": top3_produits})

if __name__ == "__main__":
    app.run(port=5000)