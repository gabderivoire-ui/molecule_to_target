
import pandas as pd

#Average pChEMBL values for each unique molecule-target pair.
def aggregate_measurements(df):
    """Average pChEMBL values for each unique molecule-target-measurement triplet."""

    df = df.groupby(
        ["canonical_smiles", "target_chembl_id", "standard_type"],
        as_index=False
    ).agg(
        pchembl_value=("pchembl_value", "mean"),
        target_protein_family=("target_protein_family", "first")
    )

    return df
