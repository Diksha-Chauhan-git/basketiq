"""Central configuration for the BasketIQ pipeline and app."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
ART_DIR = ROOT / "artifacts"
REPORT_DIR = ROOT / "report"

SEED = 42

# --- Item universe / rule mining -------------------------------------------------
N_ITEMS = 1500            # keep the N most frequently purchased products
MIN_SUPPORT = 0.007       # fraction of baskets (raise to 0.01 if mining is slow)
MIN_CONFIDENCE = 0.10
MIN_LIFT = 1.2
MAX_RULE_LEN = 3          # antecedent + consequent <= 3 items
MAX_ITEMSETS = 150_000    # safety valve: raise support automatically above this

# --- Collaborative filtering -------------------------------------------------------
CF_NEIGHBORS = 25

# --- Segmentation ------------------------------------------------------------------
K_RANGE = range(3, 8)

# --- Evaluation --------------------------------------------------------------------
TRAIN_END_Q = 0.70        # time-based split on invoice date quantiles
VALID_END_Q = 0.85
MAX_EVAL_CASES = 3000
TOP_K = (5, 10)
WEIGHT_STEP = 0.1         # grid step for hybrid weight tuning

COMPONENTS = ("rules", "cf", "segment", "popularity")
DEFAULT_WEIGHTS = {"rules": 0.4, "cf": 0.3, "segment": 0.2, "popularity": 0.1}

# Stock codes that are fees / adjustments rather than products
NON_PRODUCT_CODES = {
    "POST", "D", "M", "DOT", "CRUK", "PADS", "AMAZONFEE", "BANK CHARGES",
    "TEST001", "TEST002", "ADJUST", "ADJUST2", "SAMPLES", "SP1002", "C2", "B", "S",
}
