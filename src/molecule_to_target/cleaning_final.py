

import os
import pandas as pd

from src.molecule_to_target.registry import load_csv, write_df_to_csv

from src.molecule_to_target.datacleaning import (
    remove_smiles_na,
    drop_unused_col
)

from src.molecule_to_target.cleaning import (
    filter_families,
    create_binding_label
)


def run_cleaning(path_raw_data, path_clean):

    # 1. Load raw dataset
    df = load_csv(path_raw_data)

    print("Raw dataset:", df.shape)

    # 2. Remove missing SMILES
    df = remove_smiles_na(df)

    # 3. Drop unused columns
    df = drop_unused_col(df)

    # 4. Keep only GPCR and Protease
    df = filter_families(df)

    # 5. Create binary binding label
    df = create_binding_label(df)

    # 6. Display results
    print("\nCleaned dataset:", df.shape)

    print("\nTarget families:")
    print(df["target_protein_family"].value_counts())

    print("\nBinding labels:")
    print(df["binding_label"].value_counts())

    # 7. Save cleaned dataset
    write_df_to_csv(df, path_clean)

    print("\nCleaning completed!")

    return df


if __name__ == "__main__":

    path_raw = os.getenv("PATH_ROW_DATA")
    path_clean = os.getenv("PATH_CLEANED_DATA")

    df_clean = run_cleaning(path_raw, path_clean)
