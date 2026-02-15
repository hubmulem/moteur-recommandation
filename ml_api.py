
from flask import Flask, request, jsonify, render_template, redirect, url_for, session
import joblib
import pandas as pd
import sqlite3
from datetime import datetime

app = Flask(__name__)
app.secret_key = "super_secret_key_bank_demo_2026"

# =========================
# COMPTE CONSEILLER (DEMO)
# =========================
CONSEILLER = {
    "username": "conseiller",
    "password": "bank123"
}

# =========================
# Charger le modèle et encodeurs
# =========================
model = joblib.load("modele_recommandation.pkl")
le_profession = joblib.load("encoder_profession.pkl")
le_categorie = joblib.load("encoder_categorie.pkl")
le_produit = joblib.load("encoder_produit.pkl")


def normalize(text):
    return text.strip().capitalize()


# =========================
# INIT DB
# =========================
def init_db():
    conn = sqlite3.connect("banque.db")
    cursor = conn.cursor()
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS simulations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        client_nom TEXT,
        produit_recommande TEXT,
        score TEXT,
        feedback TEXT,
        inscription INTEGER,
        date_simulation TEXT
    )
    """)
    conn.commit()
    conn.close()


# =========================
# LOGIN CONSEILLER
# =========================
@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        if username == CONSEILLER["username"] and password == CONSEILLER["password"]:
            session["user"] = username
            return redirect(url_for("dashboard"))
        else:
            return render_template("login.html", error="Identifiants incorrects")

    return render_template("login.html")


# =========================
# DASHBOARD CONSEILLER (protégé)
# =========================
@app.route("/")
@app.route("/dashboard")
def dashboard():
    if "user" not in session:
        return redirect(url_for("login"))

    return render_template("index.html")


# =========================
# LOGOUT
# =========================
@app.route("/logout")
def logout():
    session.pop("user", None)
    return redirect(url_for("login"))


# =========================
# API JSON (Postman)
# =========================
@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    result = process_prediction(data)
    return jsonify({"top_3_recommandations": result})


# =========================
# ROUTE CLIENT - Formulaire et prédiction
# =========================
@app.route("/client")
def espace_client():
    return render_template("client.html")


@app.route("/client/predict", methods=["POST"])
def client_predict():
    data = request.form.to_dict()

    # Convertir types numériques
    for key in data:
        try:
            data[key] = float(data[key])
        except:
            pass

    result = process_prediction(data)

    # Sauvegarder en base
    conn = sqlite3.connect("banque.db")
    cursor = conn.cursor()
    cursor.execute("""
    INSERT INTO simulations (client_nom, produit_recommande, score, feedback, inscription, date_simulation)
    VALUES (?, ?, ?, ?, ?, ?)
    """, (
        data["client_nom"],
        result[0]["produit"],
        result[0]["score"],
        "",
        0,
        datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ))
    conn.commit()
    conn.close()

    return render_template("client.html", recommendations=result, client_nom=data["client_nom"])


# =========================
# ROUTE CLIENT - Feedback et inscription
# =========================
@app.route("/client/feedback", methods=["POST"])
def client_feedback():
    conn = sqlite3.connect("banque.db")
    cursor = conn.cursor()
    cursor.execute("""
    UPDATE simulations
    SET feedback = ?, inscription = ?
    WHERE id = (SELECT MAX(id) FROM simulations)
    """, (
        request.form["feedback"],
        1 if request.form.get("inscription") == "oui" else 0
    ))
    conn.commit()
    conn.close()
    return redirect("/client")


# =========================
# ROUTE CONSEILLER - Visualisation
# =========================
@app.route("/conseiller")
def espace_conseiller():
    if "user" not in session:
        return redirect(url_for("login"))

    conn = sqlite3.connect("banque.db")
    cursor = conn.cursor()
    cursor.execute("SELECT * FROM simulations ORDER BY date_simulation DESC")
    data = cursor.fetchall()
    conn.close()

    return render_template("conseiller.html", simulations=data)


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
            "score": str(round(float(proba[i]) * 100, 1)) + "%"
        }
        for i in top3_indices
    ]

    return top3_produits


# =========================
# LANCEMENT
# =========================
if __name__ == "__main__":
    init_db()
    app.run(port=5000)
