# Oversample the minority family to match the majority family
def balance_families(df, random_state=42):


    max_count = df["target_protein_family"].value_counts().max()

    df_balanced = (
        df.groupby("target_protein_family", group_keys=False)
        .apply(
            lambda x: x.sample(
                n=max_count,
                replace=len(x) < max_count,
                random_state=random_state
            )
        )
        .reset_index(drop=True)
    )

    return df_balanced
