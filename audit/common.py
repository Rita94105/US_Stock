"""Shared helpers for the data-audit scripts. Everything reads the local .cache/ (read-only)."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / ".cache"
OUT = ROOT / "audit" / "output"


def ensure_out() -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT


def load_universe() -> pd.DataFrame | None:
    f = CACHE / "universe.csv"
    return pd.read_csv(f) if f.exists() else None


def load_prices_wide() -> pd.DataFrame | None:
    f = CACHE / "prices.parquet"
    return pd.read_parquet(f) if f.exists() else None


def split_ticker(wide: pd.DataFrame, ticker: str) -> pd.DataFrame:
    sub = wide[ticker]
    if isinstance(sub, pd.Series):
        return pd.DataFrame()
    cols = [c for c in ("Open", "High", "Low", "Close", "Volume") if c in sub.columns]
    return sub[cols].dropna(subset=["Close"]) if "Close" in cols else pd.DataFrame()
