"""Technical indicator calculations (all computed on adjusted daily bars)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class IndicatorParams:
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    rsi_period: int = 14
    kdj_period: int = 9
    mfi_period: int = 14
    vwma_period: int = 20
    aroon_period: int = 25
    ao_fast: int = 5
    ao_slow: int = 34
    coppock_roc_short: int = 10
    coppock_roc_long: int = 14
    coppock_wma: int = 11
    ema_short: int = 20
    ema_mid: int = 60
    ema_long: int = 120
    rs_lookback: int = 63
    vp_lookback: int = 252
    vp_bins: int = 50

    @property
    def min_bars(self) -> int:
        return max(self.ema_long + 10, self.ao_slow + 5, self.aroon_period + 1, 60)


def _ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def _bool(s: pd.Series) -> pd.Series:
    return s.astype("boolean").fillna(False).astype(bool)


def _wilder_rsi(close: pd.Series, n: int) -> pd.Series:
    diff = close.diff()
    gain = diff.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    loss = (-diff.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + gain / loss)


def compute_daily_indicators(df: pd.DataFrame, p: IndicatorParams) -> pd.DataFrame:
    """Every daily indicator. All of these are causal: row t only uses data <= t, so the frame
    can be computed once on full history and sliced at any date without look-ahead."""
    high, low, close, volume = df["High"], df["Low"], df["Close"], df["Volume"]

    # MACD (daily)
    dif = _ema(close, p.macd_fast) - _ema(close, p.macd_slow)
    dea = _ema(dif, p.macd_signal)

    # VWMA vs SMA
    vol_sum = volume.rolling(p.vwma_period).sum()
    vwma = (close * volume).rolling(p.vwma_period).sum() / vol_sum.replace(0, np.nan)
    sma = close.rolling(p.vwma_period).mean()

    # MFI
    typical = (high + low + close) / 3
    money_flow = typical * volume
    pos_flow = money_flow.where(typical > typical.shift(1), 0.0).rolling(p.mfi_period).sum()
    neg_flow = money_flow.where(typical < typical.shift(1), 0.0).rolling(p.mfi_period).sum()
    mfi = 100 - 100 / (1 + pos_flow / neg_flow.replace(0, np.nan))

    # KDJ (9,3,3)
    low_n = low.rolling(p.kdj_period).min()
    high_n = high.rolling(p.kdj_period).max()
    rsv = (close - low_n) / (high_n - low_n).replace(0, np.nan) * 100
    kdj_k = rsv.ewm(com=2, adjust=False).mean()
    kdj_d = kdj_k.ewm(com=2, adjust=False).mean()

    # Aroon: position of the highest high / lowest low inside the window (0 = oldest, n = today),
    # so Aroon-Up = 100 when the highest high is today (StockCharts definition)
    n = p.aroon_period
    pos_of_high = high.rolling(n + 1).apply(np.argmax, raw=True)
    pos_of_low = low.rolling(n + 1).apply(np.argmin, raw=True)
    aroon_up = 100 * pos_of_high / n
    aroon_down = 100 * pos_of_low / n

    # Awesome Oscillator
    median_price = (high + low) / 2
    ao = median_price.rolling(p.ao_fast).mean() - median_price.rolling(p.ao_slow).mean()

    # Coppock curve (WMA of ROC10 + ROC14, in percent)
    roc = close.pct_change(p.coppock_roc_short) * 100 + close.pct_change(p.coppock_roc_long) * 100
    w = p.coppock_wma
    weights = np.arange(1, w + 1) / (w * (w + 1) / 2)
    coppock = roc.rolling(w).apply(lambda x: float(np.dot(x, weights)), raw=True)

    e_short, e_mid, e_long = _ema(close, p.ema_short), _ema(close, p.ema_mid), _ema(close, p.ema_long)

    out = pd.DataFrame(
        {
            "close": close,
            "dif": dif,
            "dea": dea,
            "vwma": vwma,
            "sma": sma,
            "mfi": mfi,
            "rsi": _wilder_rsi(close, p.rsi_period),
            "kdj_k": kdj_k,
            "kdj_d": kdj_d,
            "aroon_up": aroon_up,
            "aroon_down": aroon_down,
            "ao": ao,
            "coppock": coppock,
            "ema_short": e_short,
            "ema_mid": e_mid,
            "ema_long": e_long,
        }
    )
    out["ao_rising"] = _bool((ao > 0) & (ao > ao.shift(1)))
    out["ema_align"] = _bool((close > e_short) & (e_short > e_mid) & (e_mid > e_long))

    # extra values used by the buy/sell advice
    prev_close = close.shift(1)
    true_range = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    out["atr14"] = true_range.rolling(14).mean()
    out["vol_ratio"] = volume / volume.rolling(20).mean().replace(0, np.nan)
    gold = (dif > dea) & (dif.shift(1) <= dea.shift(1))
    death = (dif < dea) & (dif.shift(1) >= dea.shift(1))
    out["macd_gold_5d"] = _bool(gold.rolling(5).sum() > 0)
    out["macd_death_5d"] = _bool(death.rolling(5).sum() > 0)
    out["sma200"] = close.rolling(200).mean()
    return out


def weekly_macd_above0_series(close: pd.Series, p: IndicatorParams) -> pd.Series:
    """Weekly MACD above zero, indexed by week-ending Friday. A bar dated Friday s is a complete
    week, so querying .loc[:t] only ever sees completed weeks -> point-in-time safe."""
    weekly = close.resample("W-FRI").last().dropna()
    w_dif = _ema(weekly, p.macd_fast) - _ema(weekly, p.macd_slow)
    w_dea = _ema(w_dif, p.macd_signal)
    return _bool((w_dif > 0) & (w_dea > 0))


def compute_indicators(df: pd.DataFrame, p: IndicatorParams) -> pd.DataFrame:
    """Return every indicator as a column aligned with the price bars (daily + weekly MACD)."""
    out = compute_daily_indicators(df, p)
    wk = weekly_macd_above0_series(df["Close"], p)
    out["wk_macd_above0"] = _bool(wk.reindex(df.index, method="ffill"))
    return out


def volume_profile(df: pd.DataFrame, lookback: int = 252, bins: int = 50) -> dict:
    """Volume Profile of the last `lookback` bars: POC and the 70% value area."""
    d = df.tail(lookback)
    lo, hi = float(d["Low"].min()), float(d["High"].max())
    if not hi > lo:
        return {"poc": hi, "vah": hi, "val": lo, "price": np.array([hi]), "volume": np.array([0.0])}
    edges = np.linspace(lo, hi, bins + 1)
    typical = (d["High"] + d["Low"] + d["Close"]).to_numpy() / 3
    idx = np.clip(np.digitize(typical, edges) - 1, 0, bins - 1)
    vol = np.bincount(idx, weights=d["Volume"].to_numpy(dtype=float), minlength=bins)
    price = (edges[:-1] + edges[1:]) / 2

    poc_i = int(vol.argmax())
    total = vol.sum()
    target = 0.7 * total
    i = j = poc_i
    acc = vol[poc_i]
    while acc < target and (i > 0 or j < bins - 1):
        up = vol[j + 1] if j < bins - 1 else -1.0
        down = vol[i - 1] if i > 0 else -1.0
        if up >= down:
            j += 1
            acc += up
        else:
            i -= 1
            acc += down
    return {"poc": float(price[poc_i]), "vah": float(edges[j + 1]), "val": float(edges[i]),
            "price": price, "volume": vol}


def snapshot_row(df: pd.DataFrame, last: pd.Series, vp: dict, p: IndicatorParams,
                 spy_series: pd.Series | None = None) -> dict:
    """One snapshot row from a (daily) indicator row + volume profile of `df` (both must already
    be restricted to data <= the as-of date; the indicator row is causal by construction)."""
    lb = p.rs_lookback
    row = {
        "close": float(last["close"]),
        "dif": float(last["dif"]),
        "dea": float(last["dea"]),
        "wk_macd_above0": bool(last["wk_macd_above0"]),
        "vwma": float(last["vwma"]),
        "sma": float(last["sma"]),
        "mfi": float(last["mfi"]),
        "rsi": float(last["rsi"]),
        "kdj_k": float(last["kdj_k"]),
        "kdj_d": float(last["kdj_d"]),
        "aroon_up": float(last["aroon_up"]),
        "aroon_down": float(last["aroon_down"]),
        "ao": float(last["ao"]),
        "ao_rising": bool(last["ao_rising"]),
        "coppock": float(last["coppock"]),
        "ema_align": bool(last["ema_align"]),
        "vp_poc": vp["poc"],
        "vp_vah": vp["vah"],
        "vp_val": vp["val"],
        "ema_short_val": float(last["ema_short"]),
        "ema_mid_val": float(last["ema_mid"]),
        "atr14": float(last["atr14"]),
        "vol_ratio": float(last["vol_ratio"]),
        "macd_gold_5d": bool(last["macd_gold_5d"]),
        "macd_death_5d": bool(last["macd_death_5d"]),
        "above_sma200": float(last["close"] > last["sma200"]) if pd.notna(last["sma200"]) else np.nan,
    }
    if len(df) > lb:
        row["ret_3m"] = float(df["Close"].iloc[-1] / df["Close"].iloc[-1 - lb] - 1)
    else:
        row["ret_3m"] = np.nan
    if spy_series is not None and len(df) > lb:
        spy_close = spy_series.reindex(df.index).ffill()
        ratio = df["Close"] / spy_close
        row["rs_3m"] = float(ratio.iloc[-1] / ratio.iloc[-1 - lb] - 1) if ratio.iloc[-1 - lb] > 0 else np.nan
    else:
        row["rs_3m"] = np.nan
    return row


def build_snapshot(prices: dict[str, pd.DataFrame], p: IndicatorParams, spy: pd.Series | pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per ticker holding the latest value of every indicator."""
    spy_series = spy["Close"] if isinstance(spy, pd.DataFrame) else spy
    rows = []
    for ticker, df in prices.items():
        if len(df) < p.min_bars:
            continue
        ind = compute_indicators(df, p)
        vp = volume_profile(df, p.vp_lookback, p.vp_bins)
        rows.append({"ticker": ticker, **snapshot_row(df, ind.iloc[-1], vp, p, spy_series)})
    snap = pd.DataFrame(rows).set_index("ticker")
    if not snap.empty:
        snap["rs_rank"] = snap["rs_3m"].rank(pct=True)
    return snap
