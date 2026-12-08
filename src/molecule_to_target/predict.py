"""Chargement des artefacts et prédiction d'affinité molécule-récepteur."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from keras.models import load_model

RACINE_PROJET = Path(__file__).resolve().parents[2]
DOSSIER_MODELES = RACINE_PROJET / "models_eloi"

_generateur_morgan = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def to_fingerprint(smiles):
    """Transforme un SMILES en vecteur binaire de sous-structures."""
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return np.zeros(2048, dtype=np.int8)
    return np.array(_generateur_morgan.GetFingerprint(molecule), dtype=np.int8)


def charger_artefacts(dossier=DOSSIER_MODELES):
    """Charge les deux modèles et les trois objets d'encodage."""
    dossier = Path(dossier)
    return {
        "model_fp":          load_model(dossier / "model_fp.keras"),
        "gb_te":             joblib.load(dossier / "gb_te.joblib"),
        "encoder_recepteur_v2": joblib.load(dossier / "encoder_recepteur_v2.joblib"),
        "encoder_type_v2":      joblib.load(dossier / "encoder_type_v2.joblib"),
        "moyennes":          joblib.load(dossier / "moyennes_par_recepteur.joblib"),
    }


def predire_affinite(smiles, recepteurs, types_mesure, artefacts):
    """Renvoie le pChEMBL prédit, moyenne du réseau et du gradient boosting."""

    donnees = pd.DataFrame({
        "canonical_smiles": smiles,
        "target_chembl_id": recepteurs,
        "standard_type":    types_mesure,
    })

    recepteurs_connus = set(artefacts["encoder_recepteur_v2"].categories_[0])
    inconnus = sorted(set(donnees["target_chembl_id"]) - recepteurs_connus)
    if inconnus:
        raise ValueError(f"récepteurs hors catalogue : {inconnus}")

    molecules = donnees["canonical_smiles"].map(Chem.MolFromSmiles)
    if molecules.isna().any():
        invalides = donnees.loc[molecules.isna(), "canonical_smiles"].tolist()
        raise ValueError(f"SMILES invalides : {invalides}")

    X_fingerprint = np.stack(donnees["canonical_smiles"].map(to_fingerprint))
    X_recepteur = (artefacts["encoder_recepteur_v2"]
                   .transform(donnees[["target_chembl_id"]]).ravel().astype(int))
    X_type = artefacts["encoder_type_v2"].transform(donnees[["standard_type"]])
    moyenne_recepteur = (donnees["target_chembl_id"]
                         .map(artefacts["moyennes"]).values.reshape(-1, 1))

    prediction_reseau = artefacts["model_fp"].predict(
        {"fingerprint": X_fingerprint, "recepteur": X_recepteur, "std_type": X_type},
        verbose=0).ravel()

    prediction_gb = artefacts["gb_te"].predict(
        np.hstack([X_fingerprint, moyenne_recepteur, X_type]))

    return (prediction_reseau + prediction_gb) / 2
