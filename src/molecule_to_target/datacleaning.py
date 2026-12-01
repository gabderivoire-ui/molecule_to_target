#IMPORT
import os
import pandas as pd
from src.molecule_to_target.registry import load_csv, write_df_to_csv

#DATA CLEANING STEP 1 AND 2 + UTILITIES FUNCTIONS + LOAD AND STEP 1 AND 2
#INPUT: RAW DATA STORED IN path_raw DEFINED IN loadandclean12()
#OUTPUT: DF WITH NO SMILES NA AND USED (22) COLUMNS DROPPED, SAVED IN path_cl12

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



def loadandclean12(path_raw_data, path_clean):
    df = load_csv(path_raw_data)
    df1 = remove_smiles_na(df)
    df2 = drop_unused_col(df1)
    write_df_to_csv(df2, path_clean)
    return

if __name__ == "__main__":
    loadandclean12(os.getenv("PATH_ROW_DATA"), os.getenv("PATH_CLEANED_DATA"))
