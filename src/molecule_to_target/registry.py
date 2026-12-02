import pandas as pd

def load_csv(path_csv):
    df = pd.read_csv(path_csv)
    return(df)

def write_df_to_csv(df, path):
    df.to_csv(path, index=False)
    return
