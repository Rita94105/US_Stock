"""Shared fixtures: synthetic OHLCV data with fixed seeds. All tests run offline (network is mocked)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def make_bars(close, start="2025-01-01", volume=1_000_000.0, spread=0.5):
    """Build an OHLCV DataFrame from a close-price array (business-day index)."""
    close = pd.Series(np.asarray(close, dtype=float), index=pd.bdate_range(start, periods=len(close)))
    return pd.DataFrame({
        "Open": close,
        "High": close + spread,
        "Low": close - spread,
        "Close": close,
        "Volume": volume if np.isscalar(volume) else pd.Series(np.asarray(volume, dtype=float), index=close.index),
    })


@pytest.fixture
def trend_bars():
    """300 bars of an upward trend with noise and varying volume."""
    rng = np.random.default_rng(42)
    n = 300
    close = 100 + np.cumsum(rng.normal(0.3, 1.0, n))
    vol = 1_000_000 + rng.integers(-100_000, 100_000, n).astype(float)
    return make_bars(close, volume=vol)


@pytest.fixture
def flat_bars():
    """60 bars where nothing ever moves (all denominators are zero)."""
    return make_bars([50.0] * 60)


@pytest.fixture
def up_limit_bars():
    """60 bars of consecutive new highs (every day is the highest high)."""
    return make_bars(np.arange(100.0, 160.0))


@pytest.fixture
def down_limit_bars():
    """60 bars of consecutive new lows."""
    return make_bars(np.arange(160.0, 100.0, -1.0))


@pytest.fixture
def short_bars():
    """30 bars: shorter than IndicatorParams.min_bars (130)."""
    rng = np.random.default_rng(7)
    return make_bars(100 + np.cumsum(rng.normal(0, 1, 30)))


@pytest.fixture
def zigzag_bars():
    """60 bars alternating +1 / -1 (RSI and MFI should settle near 50)."""
    close = 100 + np.cumsum(np.where(np.arange(60) % 2 == 0, 1.0, -1.0))
    return make_bars(close)


@pytest.fixture
def linear_bars():
    """30 bars closing at 100, 101, ..., 129 (hand-calculable VWMA / RSI)."""
    return make_bars(np.arange(100.0, 130.0))


@pytest.fixture
def spy_df(trend_bars):
    """A full OHLCV benchmark, like prices['SPY'] (build_snapshot computes indicators for it too)."""
    return trend_bars.copy()


# --------------------------------------------------------------------------- snapshot rows for screen / advice tests
GOOD_ROW = dict(
    sector_favor=1.0, dif=1.0, dea=0.5, wk_macd_above0=True, ema_align=True,
    close=110.0, vwma=100.0, sma=99.0, mfi=60.0,
    aroon_up=80.0, aroon_down=10.0, ao=1.0, ao_rising=True, rs_3m=0.05,
    rsi=60.0, kdj_k=70.0, kdj_d=60.0, coppock=1.0,
    vp_poc=105.0, vp_val=90.0, ema_mid_val=95.0, atr14=2.0,
    vol_ratio=1.5, macd_gold_5d=False, macd_death_5d=False,
    roe=0.20, eps_growth=20.0, peg=0.5, trailing_eps=5.0,
    debt_to_fcf=1.0, debt_to_equity=0.3,
)


def snap_row(**overrides):
    """One stock's snapshot row with 'everything good' defaults."""
    return {**GOOD_ROW, **overrides}


def make_snapshot(rows: dict) -> pd.DataFrame:
    """rows: {ticker: overrides} -> snapshot DataFrame indexed by ticker."""
    return pd.DataFrame({tk: snap_row(**kw) for tk, kw in rows.items()}).T


@pytest.fixture
def good_snapshot():
    return make_snapshot({"AAA": {}, "BBB": {"rsi": 55.0}, "CCC": {"rs_3m": 0.10}})


# --------------------------------------------------------------------------- macro helpers for market tests
def fred_series(values, end="2026-12-04", freq="D"):
    idx = pd.date_range(end=end, periods=len(values), freq=freq)
    return pd.Series(np.asarray(values, dtype=float), index=pd.DatetimeIndex(idx))
