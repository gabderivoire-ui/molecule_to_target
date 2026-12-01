
import pandas as pd

# Keep only GPCR and Protease families
def filter_families(df):


    families_to_keep = [
        "GPCR_Membrane_Receptor",
        "Protease_Hydrolase"
    ]

    df_filtered = df[
        df["target_protein_family"].isin(families_to_keep)
    ].copy()

    return df_filtered



#Create a binary binding label based on pChEMBL.
    pChEMBL < 6: 0
    pChEMBL >= 6: 1

def create_binding_label(df):

    df = df[df["pchembl_value"].notna()].copy()

    df["binding_label"] = (
        df["pchembl_value"] >= 6
    ).astype(int)

    return df


#Apply the cleaning pipeline:

def clean_dataset(df):

    # 1. Keep only GPCR and Protease
    df = filter_families(df)

    # 2. Create binary binding label
    df = create_binding_label(df)

    return df

df_clean = clean_dataset(df)

df_clean["target_protein_family"].value_counts()
