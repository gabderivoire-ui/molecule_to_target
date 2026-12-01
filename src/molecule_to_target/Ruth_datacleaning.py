#IMPORT
import os
import pandas as pd

#DATA CLEANING STEP 1 AND 2 + UTILITIES FUNCTIONS

#STEP 1: FUNCTION REMOVING SMILES N/A ROWS FROM RAW DATA

def remove_smiles_na(df_raw):
    df_remove_smilesna = df_raw.dropna(subset=["canonical_smiles"])
    return(df_remove_smilesna)

#STEP2: FUNCTION REMOVING unused (22) 22 COLS FROM DATAFRAME WITHOUT SMILES NaN
def drop_unused_col(df_remove_smilesna):
    drop_col = ['molecule_pref_name',
       'target_pref_name',
       'target_organism', 'target_tax_id',
       'standard_relation', 'standard_value', 'standard_units',
       'assay_chembl_id', 'assay_type', 'assay_description',
       'bao_format', 'bao_label', 'ligand_efficiency', 'document_chembl_id',
       'document_journal', 'document_year', 'affinity_potency_tier',
       'assay_concordance_standard',
       'drug_druggability_profile', 'ligand_efficiency_category',
       'evidence_span', 'cot_rationale']

    df_nan_sup_and_drop_col = df_remove_smilesna.drop(columns=drop_col)
    return(df_nan_sup_and_drop_col)

#UTILITIES FUNCTIONS FOR INFO ABOUT A DF
def ut_shape(df):
    print(df.shape)
    return


def ut_head_5(df):
    print(df.head())
    return

def ut_isna(df):
    print(df.df.isna().sum())
    return

def ut_types(df):
    print(df.dtypes)
    return

def ut_unique_val_per_col(df):
    for col in df.columns:
        print(
        f"{col:30} | type={df[col].dtype} | uniques={df[col].nunique()}")
    df.isna().sum()
    return

def load(url):
    df = pd.read_csv(url)
    return(df)


def loadandclean12():
    path_raw = "/home/rdana/code/gabderivoire-ui/molecule_to_target/data/raw_data/drug_target_binding_affinity_telemetry_enriched.csv"
    path_cl12 = "/home/rdana/code/gabderivoire-ui/molecule_to_target/data/data_cleaned/df_nonasmiles_unusedcolremoved.csv"
    df = load(path_raw)
    ut_shape(df)
    df1 = remove_smiles_na(df)
    ut_shape(df1)
    df2 = drop_unused_col(df1)
    ut_shape(df2)
    ut_head_5(df2)
    ut_unique_val_per_col(df2)
    ut_types(df2)
    df2.to_csv(path_cl12, index=False)

if __name__ == "__main__":
    loadandclean12()

73
