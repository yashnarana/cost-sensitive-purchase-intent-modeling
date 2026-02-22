import numpy as np
import pandas as pd

def add_total_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Totals
    df["Total_Duration"] = (
        df["Administrative_Duration"] + df["Informational_Duration"] + df["ProductRelated_Duration"]
    )
    df["Total_Pages"] = df["Administrative"] + df["Informational"] + df["ProductRelated"]

    # Log transforms (log1p)
    df["Total_Duration_log"] = np.log1p(df["Total_Duration"])
    df["Total_Pages_log"] = np.log1p(df["Total_Pages"])
    return df