"""Independent, loop-based reference implementations of every indicator.

Written differently from screener/indicators.py (explicit loops instead of
vectorized pandas ops) so that agreement between the two is real evidence,
not a shared bug. Formulas follow the standard definitions (Wilder RSI,
StockCharts Aroon, SMA-based ATR as currently implemented, etc.).
"""
import numpy as np


def _ewm(vals, alpha):
    """ewm(adjust=False) with NaNs skipped (pandas semantics), seeded with the first valid value."""
    out, y = [], None
    for x in vals:
        if np.isnan(x):
            out.append(np.nan)
            continue
        y = x if y is None else alpha * x + (1 - alpha) * y
        out.append(y)
    return np.array(out)


def ref_ema_span(vals, n):
    """EMA with span=n semantics: alpha = 2/(n+1), adjust=False."""
    return _ewm(vals, 2.0 / (n + 1))


def ref_sma(vals, n):
    vals = np.asarray(vals, dtype=float)
    out = np.full(len(vals), np.nan)
    for i in range(n - 1, len(vals)):
        out[i] = np.mean(vals[i - n + 1:i + 1])
    return out


def ref_rsi_wilder(close, n):
    close = np.asarray(close, dtype=float)
    diff = np.concatenate([[np.nan], np.diff(close)])
    gain = _ewm(np.clip(diff, 0, None), 1.0 / n)
    loss = _ewm(np.clip(-diff, 0, None), 1.0 / n)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = gain / loss
    return 100 - 100 / (1 + ratio)


def ref_macd(close, fast=12, slow=26, signal=9):
    close = np.asarray(close, dtype=float)
    dif = ref_ema_span(close, fast) - ref_ema_span(close, slow)
    dea = ref_ema_span(dif, signal)
    return dif, dea


def ref_vwma(close, volume, n):
    close, volume = np.asarray(close, float), np.asarray(volume, float)
    out = np.full(len(close), np.nan)
    for i in range(n - 1, len(close)):
        v = volume[i - n + 1:i + 1].sum()
        out[i] = (close[i - n + 1:i + 1] * volume[i - n + 1:i + 1]).sum() / v if v != 0 else np.nan
    return out


def ref_mfi(high, low, close, volume, n):
    high, low, close, volume = (np.asarray(x, float) for x in (high, low, close, volume))
    typical = (high + low + close) / 3
    mf = typical * volume
    prev_typical = np.concatenate([[np.nan], typical[:-1]])  # first bar: NaN comparison -> counts as neither
    pos_flow = np.where(typical > prev_typical, mf, 0.0)
    neg_flow = np.where(typical < prev_typical, mf, 0.0)
    out = np.full(len(close), np.nan)
    for i in range(n - 1, len(close)):  # rolling(n).sum() first valid at index n-1
        pos = pos_flow[i - n + 1:i + 1].sum()
        neg = neg_flow[i - n + 1:i + 1].sum()
        neg = np.nan if neg == 0 else neg  # code: neg_flow.replace(0, nan)
        with np.errstate(divide="ignore", invalid="ignore"):
            out[i] = 100 - 100 / (1 + pos / neg)
    return out


def ref_kdj(high, low, close, n):
    high, low, close = (np.asarray(x, float) for x in (high, low, close))
    out_k = np.full(len(close), np.nan)
    rsv = np.full(len(close), np.nan)
    for i in range(n - 1, len(close)):
        lo, hi = low[i - n + 1:i + 1].min(), high[i - n + 1:i + 1].max()
        rsv[i] = (close[i] - lo) / (hi - lo) * 100 if hi != lo else np.nan
    k = _ewm(rsv, 1.0 / 3)   # ewm(com=2) -> alpha = 1/(2+1) = 1/3, the classic 3-period KDJ smoothing
    d = _ewm(k, 1.0 / 3)
    return k, d, rsv


def ref_aroon(high, low, n):
    """StockCharts: Aroon-Up = 100 * (n - days_since_highest_high) / n, window includes today (n+1 bars)."""
    high, low = np.asarray(high, float), np.asarray(low, float)
    up = np.full(len(high), np.nan)
    down = np.full(len(low), np.nan)
    for i in range(n, len(high)):
        w = slice(i - n, i + 1)
        up[i] = 100 * np.argmax(high[w]) / n      # argmax position: 0=oldest … n=today
        down[i] = 100 * np.argmin(low[w]) / n
    return up, down


def ref_ao(high, low, fast=5, slow=34):
    median = (np.asarray(high, float) + np.asarray(low, float)) / 2
    return ref_sma(median, fast) - ref_sma(median, slow)


def ref_coppock(close, roc_short=10, roc_long=14, w=11):
    close = np.asarray(close, float)
    roc = np.full(len(close), np.nan)
    for i in range(roc_long, len(close)):
        roc[i] = (close[i] / close[i - roc_short] - 1) * 100 + (close[i] / close[i - roc_long] - 1) * 100
    weights = np.arange(1, w + 1) / (w * (w + 1) / 2)
    out = np.full(len(close), np.nan)
    for i in range(w - 1 + roc_long, len(close)):
        out[i] = float(np.dot(roc[i - w + 1:i + 1], weights))
    return out


def ref_atr_sma(high, low, close, n=14):
    """Current implementation: simple rolling mean of true range (NOT Wilder's RMA)."""
    high, low, close = (np.asarray(x, float) for x in (high, low, close))
    prev_close = np.concatenate([[np.nan], close[:-1]])
    # pandas .max(axis=1) skips NaN, so TR[0] = high[0] - low[0]; np.fmax reproduces that
    tr = np.fmax.reduce([high - low, np.abs(high - prev_close), np.abs(low - prev_close)])
    return ref_sma(tr, n)
