
import os
import pandas as pd

from molecule_to_target.registry import load_csv, write_df_to_csv
from molecule_to_target.datacleaning import remove_smiles_na, drop_unused_col
from molecule_to_target.cleaning import aggregate_measurements
from molecule_to_target.params import *


def run_cleaning(path_input, path_ouput):
    """Run the complete data-cleaning pipeline."""
    # 1. Load raw dataset
    df = load_csv(path_input)

    print("Raw dataset:", df.shape)

    # 2. Remove missing SMILES
    df = remove_smiles_na(df)

    # 3. Drop unused columns
    df = drop_unused_col(df)

    # 4. Aggregate measurements by molecule-target pair
    df = aggregate_measurements(df)

    # Display results
    print("\nCleaned dataset:", df.shape)

    print("\nNumber of unique molecule-target pairs:", len(df))

    print("\nRemaining duplicated pairs:")
    print(
        df.duplicated(
            subset=["canonical_smiles", "target_chembl_id"]
        ).sum()
    )

    # 6. Save cleaned dataset
    write_df_to_csv(df, path_ouput)

    print("\nCleaning completed!")

    return df


if __name__ == "__main__":

    df_clean = run_cleaning(PATH_RAW, PATH_CLEAN)
