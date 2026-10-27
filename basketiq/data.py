"""Loading and cleaning of the UCI Online Retail / Online Retail II transaction data."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import config as C

COLMAP = {
    "InvoiceNo": "invoice", "Invoice": "invoice",
    "StockCode": "stock_code", "Description": "description",
    "Quantity": "quantity", "InvoiceDate": "invoice_date",
    "UnitPrice": "price", "Price": "price",
    "CustomerID": "customer_id", "Customer ID": "customer_id",
    "Country": "country",
}
REQUIRED = ["invoice", "stock_code", "description", "quantity",
            "invoice_date", "price", "customer_id", "country"]


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read .xlsx / .csv / .parquet export of Online Retail (II) into a standard schema."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix in (".xlsx", ".xls"):
        sheets = pd.read_excel(path, sheet_name=None)   # Online Retail II has 2 sheets
        raw = pd.concat(sheets.values(), ignore_index=True)
    elif suffix == ".csv":
        try:
            raw = pd.read_csv(path)
        except UnicodeDecodeError:
            raw = pd.read_csv(path, encoding="latin-1")
    elif suffix == ".parquet":
        raw = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file type: {path.suffix}")
    return standardize(raw)


def standardize(raw: pd.DataFrame) -> pd.DataFrame:
    """Map the UCI column names (Online Retail or Online Retail II) to the standard schema."""
    raw = raw.rename(columns=COLMAP)
    missing = set(REQUIRED) - set(raw.columns)
    if missing:
        raise ValueError(f"Missing expected columns: {sorted(missing)}")
    return raw[REQUIRED]


def _non_product_mask(code: pd.Series) -> pd.Series:
    return (~code.str.contains(r"\d", regex=True)
            | code.str.startswith("GIFT")
            | code.isin(C.NON_PRODUCT_CODES))


def clean_transactions(raw: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Clean raw transactions. Returns (clean_df, cleaning_log).

    Guest checkouts (missing customer id) are KEPT: they are valid baskets for
    association-rule mining. Customer-level methods (CF, RFM) drop them later.
    """
    log: list[dict] = []
    df = raw.copy()

    def record(step: str, before: int, note: str = "") -> None:
        log.append({"step": step, "rows_before": before, "rows_after": len(df),
                    "removed": before - len(df), "note": note})

    log.append({"step": "Raw rows loaded", "rows_before": len(df), "rows_after": len(df),
                "removed": 0, "note": ""})

    df["invoice"] = df["invoice"].astype(str).str.strip()
    df["stock_code"] = df["stock_code"].astype(str).str.strip().str.upper()
    df["description"] = df["description"].astype("string").str.strip().str.upper()
    df["invoice_date"] = pd.to_datetime(df["invoice_date"], errors="coerce")
    df["customer_id"] = pd.to_numeric(df["customer_id"], errors="coerce").astype("Int64")
    df["quantity"] = pd.to_numeric(df["quantity"], errors="coerce")
    df["price"] = pd.to_numeric(df["price"], errors="coerce")

    n = len(df)
    df = df.dropna(subset=["invoice_date", "quantity", "price"])
    record("Drop rows with unparseable date / quantity / price", n)

    n = len(df)
    df = df.drop_duplicates()
    record("Drop exact duplicate rows", n)

    n = len(df)
    df = df[~df["invoice"].str.upper().str.startswith("C")]
    record("Drop cancelled invoices (invoice id starts with 'C')", n)

    n = len(df)
    df = df[df["quantity"] > 0]
    record("Drop non-positive quantities (returns / adjustments)", n)

    n = len(df)
    df = df[df["price"] > 0]
    record("Drop non-positive unit prices", n)

    n = len(df)
    df = df[~_non_product_mask(df["stock_code"])]
    record("Drop non-product codes (postage, fees, samples, gift vouchers)", n)

    # One canonical description per stock code (most frequent)
    canon = (df.dropna(subset=["description"]).groupby("stock_code")["description"]
             .agg(lambda s: s.mode().iloc[0]))
    df["description"] = df["stock_code"].map(canon)
    n = len(df)
    df = df.dropna(subset=["description"])
    record("Drop rows whose product never has a description", n)

    df["revenue"] = df["quantity"] * df["price"]
    df = df.sort_values("invoice_date").reset_index(drop=True)
    guests = int(df["customer_id"].isna().sum())
    log.append({"step": "Final clean rows", "rows_before": len(df), "rows_after": len(df),
                "removed": 0,
                "note": f"{guests:,} rows ({guests / max(len(df), 1):.1%}) are guest checkouts "
                        "(kept for rule mining, excluded from CF / RFM)"})
    return df, log
