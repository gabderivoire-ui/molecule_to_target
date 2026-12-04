import re
import tensorflow as tf
from tensorflow.keras import layers, Model
from sklearn.preprocessing import OrdinalEncoder, OneHotEncoder

SMILES_PATTERN = r"(\[[^\]]+]|Br|Cl|B|C|N|O|S|P|F|I|b|c|n|o|s|p|\(|\)|\.|=|#|-|\+|\\|/|:|~|@|%[0-9]{2}|[0-9])"



def tokenize_smiles(smiles):
    """ Découpage .Garde (Cl, Br) et les groupes entre crochets ([nH], [C@@H]) """

    return re.findall(SMILES_PATTERN, smiles)



def tokenize_column(serie):
    """ Découpe une colonne de SMILES en jetons séparés par des espaces. """

    return serie.apply(lambda s: " ".join(tokenize_smiles(s)))


def fit_encoders(train, maxlen=100):
    """Apprend le vocabulaire des SMILES et l'encodage des récepteurs sur le train."""

    vectorizer = tf.keras.layers.TextVectorization(
        split="whitespace",
        output_sequence_length=maxlen,
        standardize=None  # Indispensable pour préserver la casse des atomes (ex: Cl vs C)
    )

    vectorizer.adapt(tokenize_column(train["canonical_smiles"]).values)

    encoder_recepteur = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)
    encoder_recepteur.fit(train[["target_chembl_id"]])

    encoder_type = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    encoder_type.fit(train[["standard_type"]])

    return vectorizer, encoder_recepteur, encoder_type


def encode(df, vectorizer, encoder_recepteur, encoder_type):
    """Transforme un jeu de données avec des encodeurs déjà ajustés."""

    X_smiles = vectorizer(tokenize_column(df["canonical_smiles"]).values).numpy()

    # +1 décale les indices : 0 = inconnu, 1..N = récepteurs connus
    X_recepteur = encoder_recepteur.transform(df[["target_chembl_id"]]).ravel().astype(int) + 1

    X_type = encoder_type.transform(df[["standard_type"]])

    y = df["pchembl_value"].values

    return X_smiles, X_recepteur, X_type, y


def build_model(vocab_size, n_targets, n_types, maxlen=100):
    """Régression de l'affinité à partir du SMILES et du récepteur."""

    # Branche SMILES
    in_smiles = layers.Input(shape=(maxlen,), name="smiles")
    x = layers.Embedding(vocab_size, 64, mask_zero=True)(in_smiles)
    x = layers.Bidirectional(layers.LSTM(64))(x)

    # Branche Récepteur (n_targets + 1 pour inclure l'index 0 réservé aux inconnus)
    in_recepteur = layers.Input(shape=(1,), name="recepteur")
    t = layers.Embedding(n_targets + 1, 32)(in_recepteur)
    t = layers.Flatten()(t)  # Passe de (batch, 1, 32) à (batch, 32)

    # Branche Type de mesure (IC50, Ki, etc.)
    in_type = layers.Input(shape=(n_types,), name="std_type")
    s = layers.Dense(8, activation="relu")(in_type)

    # Fusion et régression
    z = layers.Concatenate()([x, t, s])
    z = layers.Dense(32, activation="relu")(z)
    z = layers.Dense(32, activation="relu")(z)
    sortie = layers.Dense(1)(z)

    model = Model(inputs=[in_smiles, in_recepteur, in_type], outputs=sortie)
    model.compile(loss="mse", optimizer="adam", metrics=["mae"])

    return model
