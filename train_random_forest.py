
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
import joblib

data = pd.read_csv("dataset_bancaire_5000_intelligent.csv")

le_profession = LabelEncoder()
le_categorie = LabelEncoder()
le_produit = LabelEncoder()

data["profession"] = le_profession.fit_transform(data["profession"])
data["categorie_depense_dominante"] = le_categorie.fit_transform(data["categorie_depense_dominante"])
data["produit_recommande"] = le_produit.fit_transform(data["produit_recommande"])

X = data.drop("produit_recommande", axis=1)
y = data["produit_recommande"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(
    n_estimators=300,
    max_depth=15,
    class_weight='balanced',
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy :", accuracy_score(y_test, y_pred))
print("\nRapport de classification :\n")
print(classification_report(y_test, y_pred))

joblib.dump(model, "modele_recommandation.pkl")
joblib.dump(le_profession, "encoder_profession.pkl")
joblib.dump(le_categorie, "encoder_categorie.pkl")
joblib.dump(le_produit, "encoder_produit.pkl")

print("\n✅ Modèle et encodeurs sauvegardés avec succès !")
