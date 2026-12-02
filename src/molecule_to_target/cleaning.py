
import pandas as pd

#Average pChEMBL values for each unique molecule-target pair.
def aggregate_measurements(df):

    df = df.groupby(
        ["canonical_smiles", "target_chembl_id"],
        as_index=False
    ).agg(
        pchembl_value=("pchembl_value", "mean")
    )

    return df
