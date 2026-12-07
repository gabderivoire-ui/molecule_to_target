import pandas as pd
import numpy as np
import re
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from keras import Sequential, models, regularizers
from keras.layers import Masking, LSTM, Dense
from keras import Sequential, Input, layers
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder
from keras.utils import pad_sequences
from keras.layers import TextVectorization
from keras import Model
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from keras.callbacks import ReduceLROnPlateau
from sklearn.preprocessing import OneHotEncoder
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.model_selection import RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from keras.callbacks import EarlyStopping




SMILES_PATTERN = r"(\[[^\]]+]|Br|Cl|B|C|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|%[0-9]{2}|[0-9])"


def tokenize_smiles(smiles):
    """Découpage .

    Garde (Cl, Br) et les groupes
    entre crochets ([nH], [C@@H])
    """
    return re.findall(SMILES_PATTERN, smiles)


def tokenize_column(serie):
    """Découpe une colonne de SMILES en jetons séparés par des espaces."""
    return serie.apply(lambda s: " ".join(tokenize_smiles(s)))




def split_data(path, test_size=0.2):

    """Charge le CSV nettoyé et le sépare en train et test."""

    df = pd.read_csv(path)
    return train_test_split(df, test_size=test_size, random_state=42)



def fit_encoders(train, maxlen=100):

    """Apprend le vocabulaire des SMILES et l'encodage des récepteurs sur le train."""

    vectorizer = TextVectorization(
        split="whitespace",
        output_sequence_length=maxlen,
        standardize=None,
    )
    vectorizer.adapt(tokenize_column(train["canonical_smiles"]).values)


    encoder_recepteur = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    encoder_recepteur.fit(train[["target_chembl_id"]])


    encoder_type = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoder_type.fit(train[["standard_type"]])



    return vectorizer, encoder_recepteur, encoder_type






gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

def to_fingerprint(smiles):

    """Transforme un SMILES en vecteur binaire de sous-structures."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(2048, dtype=np.int8)
    return np.array(gen.GetFingerprint(mol), dtype=np.int8)









def encode(df, vectorizer, encoder_recepteur, encoder_type):

    """Transforme un jeu de données avec des encodeurs déjà ajustés."""


    X_smiles = vectorizer(tokenize_column(df["canonical_smiles"]).values).numpy()
    X_fp = np.stack(df["canonical_smiles"].map(to_fingerprint))
    X_recepteur = encoder_recepteur.transform(df[["target_chembl_id"]]).ravel().astype(int)
    X_type = encoder_type.transform(df[["standard_type"]])
    y = df["pchembl_value"].values

    return X_smiles, X_fp, X_recepteur, X_type, y




def build_model_fp(n_recepteur, n_types):


    """Régression de l'affinité à partir des empreintes et du récepteur."""


    in_fp = layers.Input(shape=(2048,), name="fingerprint")
    x = layers.Dense(256, activation="relu",
                     kernel_regularizer=regularizers.l2(0.001))(in_fp)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(64, activation="relu")(x)

    in_recepteur = layers.Input(shape=(1,), name="recepteur")
    t = layers.Embedding(n_recepteur, 32)(in_recepteur)
    t = layers.Flatten()(t)

    in_type = layers.Input(shape=(n_types,), name="std_type")
    s = layers.Dense(8, activation="relu")(in_type)


    z = layers.Concatenate()([x, t, s])

    z = layers.Dense(32, activation="relu")(z)
    sortie = layers.Dense(1)(z)


    model = Model([in_fp, in_recepteur, in_type], sortie)

    model.compile(loss="mse",
                  optimizer="adam",
                  metrics=["mae"])

    return model
