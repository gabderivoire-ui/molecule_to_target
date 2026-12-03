import pandas as pd
from joblib import dump, load


def load_csv(path_csv):
    df = pd.read_csv(path_csv)
    return(df)

def write_df_to_csv(df, path):
    df.to_csv(path, index=False)
    return

def save_trained_model(model, model_path):
    return(dump(model, model_path))

def load_trained_model(model_path):
    model = load(model_path)
    return(model)
