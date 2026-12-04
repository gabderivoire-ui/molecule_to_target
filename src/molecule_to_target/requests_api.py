import pandas as pd
from fastapi import FastAPI
import joblib
import tensorflow as tf
from preprocess import encode
import os
from pathlib import Path
from dotenv import load_dotenv

# Etape pour recuperer le .env et pourvoir utilisé les variable d'environnement

current_dir = Path(__file__).resolve().parent
root_dir = current_dir.parent.parent
env_path = root_dir / ".env"
load_dotenv(dotenv_path=env_path)

# Chargement des chemin du model, du vectorizer et de nos 2 encodeur

model_path = os.getenv("MODEL_PATH")
vectorizer_path = os.getenv("VECTORIZER_PATH")
encoder_recepteur_path = os.getenv("ENCODER_RECEPTEUR_PATH")
encoder_type_path = os.getenv("ENCODER_TYPE_PATH")


app = FastAPI()           # Instantiate a FastAPI app

# Define a root `/` endpoint
@app.get('/')             # The decorator defines the route used in an API request
def index():              # The Python function with your code
    return {'message': "Bienvenue sur l'API de prédiction d'un score de liaison d'une molécule sur un recepteur"}


@app.get('/prediction')
def prediction(smile : str, recepteur: str, std_type: str):

    smiles = "cc1nc(CCCCCCCCCCCCN2CCCC2)c[nH]1"
    recepteur = "CHEMBL372"
    std_type = "Ki"

    test = pd.DataFrame([{
            'canonical_smiles': smiles,
            'target_chembl_id' : recepteur,
            'standard_type' : std_type,
            'pchembl_value' : 0.0
            }])

    # Charge mon vectoriser et mes encodeur
    vectorizer =  joblib.load(vectorizer_path)
    encoder_recepteur =  joblib.load(encoder_recepteur_path)
    encoder_type =  joblib.load(encoder_type_path)

    X_smiles_test, X_recepteur_test, X_type_test, y_test = encode(test, vectorizer, encoder_recepteur, encoder_type)

    X_pred = {
        "smiles": X_smiles_test,
        "recepteur" : X_recepteur_test,
        "std_type" : X_type_test
    }



    model = joblib.load(model_path)

    prediction = model.predict(X_pred)

    return {
        "smiles" : smiles,
        "recepteur" : recepteur,
        "std_type" : std_type,
        "pchembl_predit" : float(prediction[0][0])
    }
