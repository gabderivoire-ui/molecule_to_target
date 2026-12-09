import joblib
import os
from pathlib import Path

from fastapi import FastAPI
import pandas as pd

from preprocess import encode

from fastapi import FastAPI, HTTPException

from molecule_to_target.predict import charger_artefacts, predire_affinite
from keras.models import load_model

app = FastAPI()           # Instantiate a FastAPI app

#app.state.models_path = Path("models")
###############
app.state.models_path = Path("models")

#On crée le nom des fichiers qu'on voudra utilisé
# app.state.model_filename = "model_lstm.joblib"
# app.state.vectorizer_filename = "vectorizer.joblib"
# app.state.encoder_recepteur_filename = "encoder_recepteur.joblib"
# app.state.encoder_type_filename = "encoder_type.joblib"
################
app.state.model_fp_filename = "model_fp.keras"
app.state.gb_te_filename = "gb_te.joblib"
app.state.encoder_recepteur_v2_filename = "encoder_recepteur_v2.joblib"
app.state.encoder_type_v2_filename = "encoder_type_v2.joblib"
app.state.moyennes_par_recepteur_filename = "moyennes_par_recepteur.joblib"

# On crée les chemins des fichiers qu'on voudra utilisé que se soit en local ou dans le cloud
# app.state.model_path = Path(app.state.models_path, app.state.model_filename)
# app.state.vectorizer_path = Path(app.state.models_path, app.state.vectorizer_filename)
# app.state.encoder_recepteur_path = Path(app.state.models_path, app.state.encoder_recepteur_filename)
# app.state.encoder_type_path = Path(app.state.models_path, app.state.encoder_type_filename)
################
app.state.model_fp_path = Path(app.state.models_path, app.state.model_fp_filename)
app.state.gb_te_path = Path(app.state.models_path, app.state.gb_te_filename)
app.state.encoder_recepteur_v2_path = Path(app.state.models_path, app.state.encoder_recepteur_v2_filename)
app.state.encoder_type_v2_path = Path(app.state.models_path, app.state.encoder_type_v2_filename)
app.state.moyennes_par_recepteur_path = Path(app.state.models_path, app.state.moyennes_par_recepteur_filename)




app.state.bucket_name = os.getenv("GCP_BUCKET")

IS_CLOUD = os.getenv("K_SERVICE") is not None
# Chargement des chemin du model, du vectorizer et de nos 2 encodeur
if(IS_CLOUD):

    from google.cloud import storage
    storage_client = storage.Client(app.state.bucket_name)
    bucket = storage_client.bucket(app.state.bucket_name) # on recupere le bucket

    # on accede au element du bucket
    # model_blob = bucket.blob(app.state.model_filename)
    # vectorizer_blob = bucket.blob(app.state.vectorizer_filename)
    # encoder_recepteur_blob = bucket.blob(app.state.encoder_recepteur_filename)
    # encoder_type_blob = bucket.blob(app.state.encoder_type_filename)
    ###############
    model_fp_blob = bucket.blob(app.state.model_fp_filename)
    gb_te_blob = bucket.blob(app.state.gb_te_filename)
    encoder_recepteur_v2_blob = bucket.blob(app.state.encoder_recepteur_v2_filename)
    encoder_type_v2_blob = bucket.blob(app.state.encoder_type_v2_filename)
    moyennes_par_recepteur_blob = bucket.blob(app.state.moyennes_par_recepteur_filename)

    # os.mkdir(app.state.models_path) # creation du dossier pour enregiter nos telechargement
    os.mkdir(app.state.models_path)

    # On telecharge nos fichiers dans le cloud
    # model_blob.download_to_filename(app.state.model_path)
    # vectorizer_blob.download_to_filename(app.state.vectorizer_path)
    # encoder_recepteur_blob.download_to_filename(app.state.encoder_recepteur_path)
    # encoder_type_blob.download_to_filename(app.state.encoder_type_path)
    ###############
    model_fp_blob.download_to_filename(app.state.model_fp_path)
    gb_te_blob.download_to_filename(app.state.gb_te_path)
    encoder_recepteur_v2_blob.download_to_filename(app.state.encoder_recepteur_v2_path)
    encoder_type_v2_blob.download_to_filename(app.state.encoder_type_v2_path)
    moyennes_par_recepteur_blob.download_to_filename(app.state.moyennes_par_recepteur_path)

# on charge nos fichiers dans tout les cas (en local ou dans le cloud ils ont le meme chemin)
# app.state.model = joblib.load(app.state.model_path)
# app.state.vectorizer =  joblib.load(app.state.vectorizer_path)
# app.state.encoder_recepteur =  joblib.load(app.state.encoder_recepteur_path)
# app.state.encoder_type =  joblib.load(app.state.encoder_type_path)
#################
app.state.model_fp = load_model(app.state.model_fp_path)
app.state.gb_te =  joblib.load(app.state.gb_te_path)
app.state.encoder_recepteur_v2 =  joblib.load(app.state.encoder_recepteur_v2_path)
app.state.encoder_type_v2 =  joblib.load(app.state.encoder_type_v2_path)
app.state.moyennes_par_recepteur =  joblib.load(app.state.moyennes_par_recepteur_path)


# Define a root `/` endpoint
@app.get('/')
def index():
    return {'message': "Bienvenue sur l'API de prédiction d'un score de liaison d'une molécule sur un recepteur"}

@app.get("/prediction")
def prediction(smile: str = "c1nc(C2CCCc3sccc32)c[nH]1", recepteur: str = "CHEMBL372", std_type: str = "IC50"):

    try:
        artefacts = charger_artefacts(app.state.models_path)
        valeurs = predire_affinite([smile], [recepteur], [std_type], artefacts)
    except ValueError as erreur:
        raise HTTPException(status_code=422, detail=str(erreur))

    return {
        "smiles": smile,
        "recepteur": recepteur,
        "std_type": std_type,
        "pchembl_predit": round(float(valeurs[0]), 3),
   }



























# Define a root `/prediction` endpoint
# @app.get('/prediction')
# def prediction(smile : str, recepteur: str, std_type: str):

#     # smiles = "c1nc(C2CCCc3sccc32)c[nH]1"
#     # recepteur = "CHEMBL372"
#     # std_type = "Ki"

#     test = pd.DataFrame([{
#             'canonical_smiles': smile,
#             'target_chembl_id' : recepteur,
#             'standard_type' : std_type,
#             'pchembl_value' : 0.0
#             }])

#     X_smiles_test, X_recepteur_test, X_type_test, y_test = encode(test, app.state.vectorizer, app.state.encoder_recepteur, app.state.encoder_type)

#     X_pred = {
#         "smiles": X_smiles_test,
#         "recepteur" : X_recepteur_test,
#         "std_type" : X_type_test
#     }

#     prediction = app.state.model.predict(X_pred)

#     return {
#         "smiles" : smile,
#         "recepteur" : recepteur,
#         "std_type" : std_type,
#         "pchembl_predit" : float(prediction[0][0])
#     }



    _____________________________________






# import os
# from pathlib import Path



# app = FastAPI()

# DOSSIER_MODELES = Path("models_eloi")
# FICHIERS_MODELES = [
#     "model_fp.keras",
#     "gb_te.joblib",
#     "encoder_recepteur.joblib",
#     "encoder_type.joblib",
#     "moyennes_par_recepteur.joblib",
# ]

# EST_DANS_LE_CLOUD = os.getenv("K_SERVICE") is not None

# if EST_DANS_LE_CLOUD:
#     from google.cloud import storage

#     nom_bucket = os.getenv("GCP_BUCKET")
#     client_storage = storage.Client()
#     bucket = client_storage.bucket(nom_bucket)

#     DOSSIER_MODELES.mkdir(parents=True, exist_ok=True)
#     for nom_fichier in FICHIERS_MODELES:
#         bucket.blob(nom_fichier).download_to_filename(DOSSIER_MODELES / nom_fichier)

# app.state.artefacts = charger_artefacts(DOSSIER_MODELES)



# @app.get(“/”)
# def index():
#     return {“message”: “API de prédiction daffinité molécule-récepteur”}
