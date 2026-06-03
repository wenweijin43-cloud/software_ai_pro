from typing import Tuple

import pandas as pd
from sklearn.model_selection import train_test_split


REQUIRED_COLUMNS = {"title", "body", "label"}


def load_issue_data(csv_path: str) -> pd.DataFrame:
    """Read a CSV dataset and combine title/body into one text column."""
    df = pd.read_csv(csv_path)
    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_columns)}")

    df = df.copy()
    df["title"] = df["title"].fillna("")
    df["body"] = df["body"].fillna("")
    df["label"] = df["label"].fillna("").astype(str).str.strip()
    df = df[df["label"] != ""].reset_index(drop=True)
    df["text"] = (df["title"].astype(str) + " " + df["body"].astype(str)).str.strip()
    return df


def split_dataset(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """Create a stratified train/test split when class counts allow it."""
    label_counts = df["label"].value_counts()
    stratify = df["label"] if label_counts.min() >= 2 else None
    return train_test_split(
        df["text"],
        df["label"],
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )
