# app.py
import streamlit as st
import pickle
import pandas as pd
from sklearn.preprocessing import LabelEncoder

# ---- Charger le modèle ----
model_path = r"C:\Users\uder\Desktop\streamlit\model.pkl"
with open(model_path, "rb") as f:
    model = pickle.load(f)

st.title("Prédiction d'ouverture de compte bancaire")
st.write("Veuillez saisir vos informations :")

# ---- Formulaire Streamlit ----
country = st.selectbox("Pays", ["Kenya", "Tanzania", "Uganda"])
year = st.number_input("Année", min_value=2000, max_value=2030, value=2018)
location_type = st.selectbox("Type de résidence", ["Urban", "Rural"])
cellphone_access = st.selectbox("Accès téléphone portable", ["Yes", "No"])
household_size = st.number_input("Taille du ménage", min_value=1, max_value=20, value=3)
age_of_respondent = st.number_input("Âge du répondant", min_value=18, max_value=100, value=24)
gender_of_respondent = st.selectbox("Genre", ["Male", "Female"])
relationship_with_head = st.selectbox("Relation avec le chef du ménage", ["Head", "Spouse", "Other"])
marital_status = st.selectbox("Statut marital", ["Married/Living together", "Single/Never Married", "Other"])
education_level = st.selectbox("Niveau d'étude", ["No education", "Primary education", "Secondary education", "Tertiary education"])
job_type = st.selectbox("Type d'emploi", ["Government", "Self employed", "Unemployed", "Other"])

# ---- Bouton pour prédiction ----
if st.button("Prédire l'ouverture de compte bancaire"):

    # Créer DataFrame avec les valeurs saisies
    input_df = pd.DataFrame({
        "country": [country],
        "year": [year],
        "location_type": [location_type],
        "cellphone_access": [cellphone_access],
        "household_size": [household_size],
        "age_of_respondent": [age_of_respondent],
        "gender_of_respondent": [gender_of_respondent],
        "relationship_with_head": [relationship_with_head],
        "marital_status": [marital_status],
        "education_level": [education_level],
        "job_type": [job_type]
    })

    # ---- Encodage simple des colonnes catégorielles ----
    cat_cols = [
        "country","location_type","cellphone_access","gender_of_respondent",
        "relationship_with_head","marital_status","education_level","job_type"
    ]
    le = LabelEncoder()
    for col in cat_cols:
        input_df[col] = le.fit_transform(input_df[col])

    # ---- Prédiction ----
    proba = model.predict_proba(input_df)[0][1]  # Probabilité d'ouverture de compte
    prediction_class = "Oui" if proba >= 0.5 else "Non"

    # ---- Affichage ----
    st.success(f"Prédiction : {prediction_class}")
    st.info(f"Probabilité : {proba*100:.2f}%")
