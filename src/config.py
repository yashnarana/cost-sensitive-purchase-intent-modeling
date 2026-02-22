from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data" / "TEB_V2_FOR_ASSIGNMENT_NO_ERRORS_online_shoppers_intention.xlsx"
SHEET_NAME = "data_EDITED_NO_ERRORS"

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
RESULTS_DIR = REPORTS_DIR / "results"

RANDOM_SEED = 12345

# Cost model assumptions
@dataclass(frozen=True)
class CostAssumptions:
    sale_profit: float = 1000.0
    intervention_cost: float = 50.0
    uplift_prob: float = 0.20  # P(NO -> YES | intervene on true NO)

COST = CostAssumptions()

# Columns and transformations
TARGET_COL = "Revenue"
DROP_COLS = ["ROW"]  # safe if present

MONTH_ORDER = ["Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Numeric columns you used heavily
RAW_NUMERIC = [
    "Administrative", "Administrative_Duration",
    "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "PageValues",
]

# Features you log-transform and use for z-score outliers
LOG_TRANSFORM_FEATURES = [
    "Administrative", "Administrative_Duration",
    "Informational", "Informational_Duration",
    "ProductRelated", "ProductRelated_Duration",
    "BounceRates", "ExitRates", "PageValues",
]
Z_SCORE_CUTOFF = 3.0

TEST_SIZE = 0.20