import pandas as pd
from src.config import RAW_DATA_PATH


def load_raw_data():
    """Load raw cardiovascular dataset using semicolon separator."""
    return pd.read_csv(RAW_DATA_PATH, sep=";")


def clean_medical_data(df):
    """Remove medically invalid BP, height, and weight records."""
    cleaned = df[
        (df["ap_hi"] >= df["ap_lo"])
        & (df["ap_hi"].between(60, 250))
        & (df["ap_lo"].between(30, 200))
        & (df["height"].between(120, 220))
        & (df["weight"].between(30, 200))
    ].copy()
    return cleaned