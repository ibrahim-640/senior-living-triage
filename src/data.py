import pandas as pd

MAPPING = {
    "independent living": "Independent Living",
    "il": "Independent Living",
    "assisted living": "Assisted Living",
    "indep. living": "Independent Living",
    "al": "Assisted Living",
    "memory care": "Memory Care",
    "mc": "Memory Care",
    "other/mixed": "Other/Mixed",
    "other": "Other/Mixed",
    "mixed": "Other/Mixed",
    "n/a": "Other/Mixed",
}


def clean_emails(path):
    # keep_default_na=False stops Pandas from silently turning "N/A" into NaN
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    print("Raw rows:", len(df))

    # Normalize the label text
    clean = (
        df["community_type"]
        .str.strip()                               # remove invisible spaces
        .str.lower()                               # unify case
        .str.replace(r"[_\-]", " ", regex=True)    # independent_living / Assisted-Living -> spaces
        .str.replace(r"\s+", " ", regex=True)    # collapse repeated spaces
        # extra normalization steps go here, after you see the unmapped output
    )

    # Map to the four canonical classes
    df["label"] = clean.map(MAPPING)

    # Report anything the mapping didn't cover
    unmapped = df.loc[df["label"].isna() & df["community_type"].notna(), "community_type"]
    print("Unmapped values:", unmapped.value_counts().to_dict())

    # Set aside rows with no usable label
    labeled = df.dropna(subset=["label"]).copy()
    print("After dropping unlabeled:", len(labeled))

    # Remove duplicates (not email_id: copies have new ids)
    dup_cols = ["date", "sender", "subject", "body"]
    labeled = labeled.drop_duplicates(subset=dup_cols, keep="first")
    print("After dropping duplicates:", len(labeled))

    return labeled.reset_index(drop=True)
    