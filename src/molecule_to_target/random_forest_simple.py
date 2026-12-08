"""
Random Forest regression for pChEMBL prediction.

Features:
- Morgan fingerprint from canonical_smiles (radius=2, 2048 bits)
- target_chembl_id (one-hot encoding)
- standard_type (one-hot encoding)

This module reuses the project's existing model management and registry
functions.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

PATH_CLEAN = "data/clean_data/dataset_clean.csv"
MODEL_DIR = Path(__file__).resolve().parents[2] / "models"
from molecule_to_target.registry import load_csv, save_trained_model, load_trained_model
from molecule_to_target.model_mgt import instantiate_model_with_params, train_model


# ------------------------------------------------------------------
# 1. Features
# ------------------------------------------------------------------

fingerprint_generator = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=2048
)


def smiles_to_fingerprint(smiles):
    """Convert one SMILES into a Morgan fingerprint."""
    mol = Chem.MolFromSmiles(smiles)

    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")

    return np.asarray(
        fingerprint_generator.GetFingerprint(mol),
        dtype=np.float32
    )


def build_fingerprints(smiles_series):
    """Convert a Series of SMILES into a fingerprint matrix."""
    return np.vstack(smiles_series.apply(smiles_to_fingerprint).values)


# ------------------------------------------------------------------
# 2. Load data and split by molecule
# ------------------------------------------------------------------

def train_random_forest():
    df = load_csv(PATH_CLEAN)

    required_columns = [
        "canonical_smiles",
        "target_chembl_id",
        "standard_type",
        "pchembl_value",
    ]

    df = df[required_columns].dropna().copy()

    # Remove rows with invalid SMILES
    valid_smiles = df["canonical_smiles"].apply(
        lambda smiles: Chem.MolFromSmiles(smiles) is not None
    )
    df = df.loc[valid_smiles].copy()

    X_fp = build_fingerprints(df["canonical_smiles"])
    y = df["pchembl_value"].to_numpy()
    groups = df["canonical_smiles"].to_numpy()

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.2,
        random_state=42
    )

    train_idx, test_idx = next(splitter.split(X_fp, y, groups))

    # Split categorical features before fitting the encoder
    X_cat_train = df.iloc[train_idx][
        ["target_chembl_id", "standard_type"]
    ]
    X_cat_test = df.iloc[test_idx][
        ["target_chembl_id", "standard_type"]
    ]

    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )

    X_cat_train_encoded = encoder.fit_transform(X_cat_train)
    X_cat_test_encoded = encoder.transform(X_cat_test)

    X_train = np.hstack([
        X_fp[train_idx],
        X_cat_train_encoded
    ])

    X_test = np.hstack([
        X_fp[test_idx],
        X_cat_test_encoded
    ])

    y_train = y[train_idx]
    y_test = y[test_idx]

    # ------------------------------------------------------------------
    # 3. Train and evaluate the selected Random Forest
    # ------------------------------------------------------------------

    model_params = {
        "n_estimators": 100,
        "random_state": 42,
        "n_jobs": -1
    }

    model = instantiate_model_with_params(
        "RandomForestRegressor",
        model_params
    )

    # Reuse the existing training function
    model = train_model(
        model,
        X_train,
        y_train,
        save_model=False
    )

    y_pred = model.predict(X_test)

    metrics = {
        "MAE": mean_absolute_error(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
        "R2": r2_score(y_test, y_pred)
    }

    print("Random Forest – test performance")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")

    # ------------------------------------------------------------------
    # 4. Refit on the full dataset and save model + encoder
    # ------------------------------------------------------------------

    final_encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )

    X_cat_all = final_encoder.fit_transform(
        df[["target_chembl_id", "standard_type"]]
    )

    X_all = np.hstack([
        X_fp,
        X_cat_all
    ])

    final_model = instantiate_model_with_params(
        "RandomForestRegressor",
        model_params
    )

    final_model = train_model(
        final_model,
        X_all,
        y,
        save_model=False
    )

    # Save the model and encoder together so prediction uses the same encoding
    model_folder = MODEL_DIR
    model_folder.mkdir(parents=True, exist_ok=True)

    model_path = model_folder / "random_forest_pchembl.joblib"

    save_trained_model(
        {
            "model": final_model,
            "encoder": final_encoder,
            "radius": 2,
            "fp_size": 2048
        },
        model_path
    )

    print(f"\nModel saved to: {model_path}")

    return metrics


# ------------------------------------------------------------------
# 5. Predict pChEMBL for a new molecule-target pair
# ------------------------------------------------------------------

def predict_pchembl(smiles, target_chembl_id, standard_type):
    model_path = MODEL_DIR / "random_forest_pchembl.joblib"
    artifact = load_trained_model(model_path)

    fingerprint = smiles_to_fingerprint(smiles).reshape(1, -1)

    new_data = pd.DataFrame({
        "target_chembl_id": [target_chembl_id],
        "standard_type": [standard_type]
    })

    categorical = artifact["encoder"].transform(new_data)
    X_new = np.hstack([fingerprint, categorical])

    prediction = artifact["model"].predict(X_new)

    return float(prediction[0])


if __name__ == "__main__":
    train_random_forest()
