"""Load the public Aachen platelet data (Schilling et al., 2022; CC BY 4.0)."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Sequence

import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "aachen_platelets_2008_2018.csv"
DATA_SHA256 = "ebec250e42a6409627c87c47098c6003325dfaeb24ef17a2a9f5e2e0d0de2e40"


def load_aachen(path: Path = DATA_PATH) -> pd.DataFrame:
    """Daily rows with columns date, weekday (0=Mon), demand, waste, purchase, year.

    Refuses a file whose SHA-256 differs from the published copy (DATA_SHA256).
    """
    digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if digest != DATA_SHA256:
        raise ValueError(f"SHA-256 of {path} is {digest}, expected {DATA_SHA256}: not the published data file")
    raw = pd.read_csv(path)
    df = pd.DataFrame({
        "date": pd.to_datetime(raw["date"]),
        "demand": raw["Transfused"].astype(int),
        "waste": raw["Waste"].astype(int),
        "purchase": raw["Purchase"].astype(int),
    })
    df["weekday"] = df["date"].dt.weekday.astype(int)
    df["year"] = df["date"].dt.year.astype(int)
    return df[["date", "weekday", "demand", "waste", "purchase", "year"]]


def year_frame(df: pd.DataFrame, year: int) -> pd.DataFrame:
    return df[df["year"] == year].reset_index(drop=True)


def hospital_rates(df: pd.DataFrame, years: Sequence[int]) -> dict:
    """Recorded outdating and emergency-purchase rates, pooled over the given years."""
    sub = df[df["year"].isin(list(years))]
    total = sub["demand"].sum()
    return {
        "waste_rate": float(sub["waste"].sum() / total),
        "shortage_rate": float(sub["purchase"].sum() / total),
        "mean_demand": float(sub["demand"].mean()),
        "var_demand": float(sub["demand"].var(ddof=1)),
        "days": int(len(sub)),
    }
