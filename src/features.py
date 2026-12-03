def engineer_features(df):
    """Create clinical domain features and standardize binary columns."""
    feat = df.copy()

    if "age" in feat.columns:
        feat["age_years"] = (feat["age"] / 365.25).round(2)

    feat["bmi"] = (feat["weight"] / ((feat["height"] / 100.0) ** 2)).round(2)
    feat["pulse_pressure"] = feat["ap_hi"] - feat["ap_lo"]
    feat["map"] = (feat["ap_lo"] + (feat["pulse_pressure"] / 3.0)).round(2)

    if feat["gender"].max() == 2:
        feat["gender"] = feat["gender"] - 1

    cols_to_drop = [c for c in ["id", "age"] if c in feat.columns]
    feat = feat.drop(columns=cols_to_drop).drop_duplicates().reset_index(drop=True)
    return feat