import pandas as pd
from .config import DATA_PATH, SHEET_NAME, DROP_COLS

def load_data(path=DATA_PATH, sheet_name=SHEET_NAME) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet_name)
    for c in DROP_COLS:
        if c in df.columns:
            df = df.drop(columns=c)
    return df