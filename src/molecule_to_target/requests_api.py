import joblib
import os
from pathlib import Path

from fastapi import FastAPI
import pandas as pd

from preprocess import encode

app = FastAPI()           # Instantiate a FastAPI app

app.state.models_path = Path("models")

#On crée le nom des fichiers qu'on voudra utilisé
app.state.model_filename = "model_lstm.joblib"
app.state.vectorizer_filename = "vectorizer.joblib"
app.state.encoder_recepteur_filename = "encoder_recepteur.joblib"
app.state.encoder_type_filename = "encoder_type.joblib"

# On crée les chemins des fichiers qu'on voudra utilisé que se soit en local ou dans le cloud
app.state.model_path = Path(app.state.models_path, app.state.model_filename)
app.state.vectorizer_path = Path(app.state.models_path, app.state.vectorizer_filename)
app.state.encoder_recepteur_path = Path(app.state.models_path, app.state.encoder_recepteur_filename)
app.state.encoder_type_path = Path(app.state.models_path, app.state.encoder_type_filename)

app.state.bucket_name = os.getenv("GCP_BUCKET")

IS_CLOUD = os.getenv("K_SERVICE") is not None
# Chargement des chemin du model, du vectorizer et de nos 2 encodeur
if(IS_CLOUD):

    from google.cloud import storage
    storage_client = storage.Client(app.state.bucket_name)
    bucket = storage_client.bucket(app.state.bucket_name) # on recupere le bucket

    # on accede au element du bucket
    model_blob = bucket.blob(app.state.model_filename)
    vectorizer_blob = bucket.blob(app.state.vectorizer_filename)
    encoder_recepteur_blob = bucket.blob(app.state.encoder_recepteur_filename)
    encoder_type_blob = bucket.blob(app.state.encoder_type_filename)

    os.mkdir(app.state.models_path) # creation du dossier pour enregiter nos telechargement

    # On telecharge nos fichiers dans le cloud
    model_blob.download_to_filename(app.state.model_path)
    vectorizer_blob.download_to_filename(app.state.vectorizer_path)
    encoder_recepteur_blob.download_to_filename(app.state.encoder_recepteur_path)
    encoder_type_blob.download_to_filename(app.state.encoder_type_path)

# on charge nos fichiers dans tout les cas (en local ou dans le cloud ils ont le meme chemin)
app.state.model = joblib.load(app.state.model_path)
app.state.vectorizer =  joblib.load(app.state.vectorizer_path)
app.state.encoder_recepteur =  joblib.load(app.state.encoder_recepteur_path)
app.state.encoder_type =  joblib.load(app.state.encoder_type_path)

# Define a root `/` endpoint
@app.get('/')
def index():
    return {'message': "Bienvenue sur l'API de prédiction d'un score de liaison d'une molécule sur un recepteur"}

# Define a root `/prediction` endpoint
@app.get('/prediction')
def prediction(smile : str, recepteur: str, std_type: str):

    # smiles = "c1nc(C2CCCc3sccc32)c[nH]1"
    # recepteur = "CHEMBL372"
    # std_type = "Ki"

    test = pd.DataFrame([{
            'canonical_smiles': smile,
            'target_chembl_id' : recepteur,
            'standard_type' : std_type,
            'pchembl_value' : 0.0
            }])

    X_smiles_test, X_recepteur_test, X_type_test, y_test = encode(test, app.state.vectorizer, app.state.encoder_recepteur, app.state.encoder_type)

    X_pred = {
        "smiles": X_smiles_test,
        "recepteur" : X_recepteur_test,
        "std_type" : X_type_test
    }

    prediction = app.state.model.predict(X_pred)

    return {
        "smiles" : smile,
        "recepteur" : recepteur,
        "std_type" : std_type,
        "pchembl_predit" : float(prediction[0][0])
    }
