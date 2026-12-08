"""Stage 3: point-in-time backtest of the screener strategy.

Rules (every decision uses data up to the decision day's close only):
- Rebalance (weekly / biweekly / monthly): screen at the close of the rebalance day on the
  point-in-time universe, trade at the NEXT trading day's open (never at the close we decided on).
- Daily monitoring: a holding is sold at the next open if it shows >= 2 sell signals at the
  close, or if the close is below its stop reference from the last rebalance.
- Equal weight among the picked names, resized to the target at every rebalance; an optional
  regime filter scales the invested fraction (the rest stays in cash).
- Position sizes are computed from the PREVIOUS day's close (known at the open).
- Fees + slippage on every trade. Benchmark: buy-and-hold SPY at the first execution open.

Usage:
    python backtest.py --start 2021-01-01 --universe sp500 --run-name base
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from screener.advice import AdviceParams, advise_all, sell_signals
from screener.backtest_data import BENCHMARK, fetch_sp500_history, load_backtest_prices, universe_at
from screener.indicators import (IndicatorParams, compute_daily_indicators, snapshot_row,
                                 volume_profile, weekly_macd_above0_series)
from screener.market import assess_market, load_macro
from screener.screen import CONDITIONS, DEFAULT_WEIGHTS, OFF, SCORE, Thresholds, run_screen
from screener.strict_rules import rank_scores, strict_passed

OUT_DIR = Path(__file__).resolve().parent / "backtest" / "output"
CACHE_DIR = Path(__file__).resolve().parent / ".cache"
REBALANCE_FREQS = ("weekly", "biweekly", "monthly")

# a fixed large-cap list for fast smoke runs
SMOKE30 = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "AVGO", "BRK-B", "JPM",
           "XOM", "LLY", "V", "UNH", "JNJ", "PG", "MA", "HD", "COST", "NFLX",
           "AMD", "CRM", "BAC", "KO", "PEP", "MRK", "ABBV", "CVX", "WMT", "DIS"]


def default_modes() -> dict:
    return {c.key: c.default for c in CONDITIONS}


def snapshot_at(prices: dict, ind_cache: dict, wk_cache: dict, members: set, t, p: IndicatorParams,
                spy_close: pd.Series) -> pd.DataFrame:
    """Point-in-time snapshot at date t: daily indicator rows are causal (computed on full
    history, sliced at t); the weekly MACD uses only week-ending-Friday bars <= t (complete weeks)."""
    rows = []
    for tk in members:
        df = prices.get(tk)
        if df is None:
            continue
        df_t = df.loc[:t]
        if len(df_t) < p.min_bars:
            continue
        last = ind_cache[tk].loc[:t].iloc[-1].copy()
        w = wk_cache[tk].loc[:t]
        last["wk_macd_above0"] = bool(w.iloc[-1]) if len(w) else False
        vp = volume_profile(df_t, p.vp_lookback, p.vp_bins)
        rows.append({"ticker": tk, **snapshot_row(df_t, last, vp, p, spy_close)})
    snap = pd.DataFrame(rows).set_index("ticker") if rows else pd.DataFrame()
    if not snap.empty:
        snap["rs_rank"] = snap["rs_3m"].rank(pct=True)
    return snap


# --------------------------------------------------------------------------- precomputed snapshot panel
def _volume_profile_np(low: np.ndarray, high: np.ndarray, typical: np.ndarray, vol: np.ndarray,
                       lo_i: int, hi_i: int, bins: int) -> tuple[float, float, float]:
    """Same result as indicators.volume_profile on rows lo_i..hi_i (inclusive), numpy only."""
    lo, hi = float(low[lo_i:hi_i + 1].min()), float(high[lo_i:hi_i + 1].max())
    if not hi > lo:
        return hi, hi, hi
    edges = np.linspace(lo, hi, bins + 1)
    idx = np.clip(np.digitize(typical[lo_i:hi_i + 1], edges) - 1, 0, bins - 1)
    v = np.bincount(idx, weights=vol[lo_i:hi_i + 1], minlength=bins)
    price = (edges[:-1] + edges[1:]) / 2
    poc = int(v.argmax())
    acc, target = v[poc], 0.7 * v.sum()
    i = j = poc
    while acc < target and (i > 0 or j < bins - 1):
        up = v[j + 1] if j < bins - 1 else -1.0
        down = v[i - 1] if i > 0 else -1.0
        if up >= down:
            j += 1
            acc += up
        else:
            i -= 1
            acc += down
    return float(price[poc]), float(edges[i]), float(edges[j + 1])  # poc, val, vah


PANEL_COLS = ["close", "dif", "dea", "vwma", "sma", "mfi", "rsi", "kdj_k", "kdj_d", "aroon_up", "aroon_down",
              "ao", "ao_rising", "coppock", "ema_align", "ema_short", "ema_mid", "atr14", "vol_ratio",
              "macd_gold_5d", "macd_death_5d"]


def build_panel(prices: dict, hist: pd.DataFrame | None, p: IndicatorParams, start, end=None) -> pd.DataFrame:
    """Long table indexed by (date, ticker) with every snapshot column, for all trading days in
    [start, end]. Each row only uses data <= its date (see tests: equals snapshot_at)."""
    spy_close = prices[BENCHMARK]["Close"]
    idx_all = spy_close.index
    dates = idx_all[idx_all >= pd.Timestamp(start)]
    if end is not None:
        dates = dates[dates <= pd.Timestamp(end)]
    sector = dict(zip(hist["ticker"], hist["sector"])) if hist is not None and "sector" in hist else {}
    lb, lb_vp = p.rs_lookback, p.vp_lookback
    frames = []
    for tk, df in prices.items():
        if tk == BENCHMARK or len(df) < p.min_bars:
            continue
        idx = df.index
        pos = idx.searchsorted(dates, side="right") - 1            # last bar <= date
        ok = pos >= p.min_bars - 1
        if not ok.any():
            continue
        d_sel, pos = dates[ok], pos[ok]
        ind = compute_daily_indicators(df, p)
        wk = weekly_macd_above0_series(df["Close"], p).reindex(idx, method="ffill").astype("boolean").fillna(False).astype(bool)
        close = df["Close"].to_numpy(float)
        ratio = close / spy_close.reindex(idx).ffill().to_numpy(float)
        lb_ok = pos >= lb
        safe = np.where(lb_ok, pos - lb, 0)
        ret_3m = np.where(lb_ok, close[pos] / close[safe] - 1, np.nan)
        rs_3m = np.where(lb_ok & (ratio[safe] > 0), ratio[pos] / ratio[safe] - 1, np.nan)
        low, high = df["Low"].to_numpy(float), df["High"].to_numpy(float)
        typical = (low + high + close) / 3.0
        vol = df["Volume"].to_numpy(float)
        vp = np.array([_volume_profile_np(low, high, typical, vol, max(0, i - lb_vp + 1), i, p.vp_bins)
                       for i in pos])
        A = ind[PANEL_COLS].to_numpy()[pos]
        frame = pd.DataFrame(A, index=d_sel, columns=PANEL_COLS)
        frame["wk_macd_above0"] = wk.to_numpy()[pos]
        frame["vp_poc"], frame["vp_val"], frame["vp_vah"] = vp[:, 0], vp[:, 1], vp[:, 2]
        frame["ret_3m"], frame["rs_3m"] = ret_3m, rs_3m
        with np.errstate(invalid="ignore"):
            frame["above_sma200"] = (ind["close"].to_numpy()[pos] > ind["sma200"].to_numpy()[pos]).astype(float)
        frame.loc[np.isnan(ind["sma200"].to_numpy()[pos]), "above_sma200"] = np.nan
        frame["ema_short_val"] = frame.pop("ema_short")
        frame["ema_mid_val"] = frame.pop("ema_mid")
        frame["ticker"] = tk
        frame["sector"] = sector.get(tk)
        frames.append(frame)
    panel = pd.concat(frames).set_index("ticker", append=True).sort_index()
    panel.index.names = ["date", "ticker"]
    panel["rs_rank"] = panel.groupby(level="date")["rs_3m"].rank(pct=True)
    return panel


def panel_fingerprint(p: IndicatorParams, start, prices: dict) -> str:
    import hashlib
    h = hashlib.sha1(json.dumps({"p": p.__dict__, "start": str(pd.Timestamp(start).date()),
                                 "last": str(prices[BENCHMARK].index[-1].date()),
                                 "n": len(prices)}, sort_keys=True).encode())
    return h.hexdigest()[:12]


def load_or_build_panel(prices: dict, hist: pd.DataFrame | None, p: IndicatorParams, start,
                        rebuild: bool = False) -> pd.DataFrame:
    f = CACHE_DIR / f"panel_{panel_fingerprint(p, start, prices)}.pkl"
    if f.exists() and not rebuild:
        return pd.read_pickle(f)
    panel = build_panel(prices, hist, p, start)
    CACHE_DIR.mkdir(exist_ok=True)
    panel.to_pickle(f)
    return panel


def make_snapshot_fn(panel: pd.DataFrame):
    dates = set(panel.index.get_level_values("date"))

    def fn(d, favor_sectors=None):
        if d not in dates:
            return None
        snap = panel.xs(d).copy()
        if favor_sectors is not None:
            snap["sector_favor"] = snap["sector"].isin(favor_sectors).astype(float)
        return snap
    return fn


# --------------------------------------------------------------------------- regime filter (point-in-time)
# publication lag: a value is only treated as known `lag` calendar days after its observation date
MACRO_LAG_DAYS = {"DFF": 1, "DGS10": 1, "DGS2": 1, "WALCL": 7, "CPIAUCSL": 45, "INDPRO": 30}


def load_vix_history(force: bool = False) -> pd.Series:
    f = CACHE_DIR / "vix_history.parquet"
    if f.exists() and not force:
        return pd.read_parquet(f)["Close"]
    import yfinance as yf
    df = yf.download("^VIX", period="max", auto_adjust=True, progress=False, threads=False)
    close = df["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    s = close.dropna()
    s.index = pd.DatetimeIndex(s.index).tz_localize(None).normalize()
    pd.DataFrame({"Close": s}).to_parquet(f)
    return s


def make_regime_fn(prices: dict, macro: dict, vix: pd.Series):
    """regime_fn(d) -> dict(exposure, favor, verdict, stage) using only data known at date d."""
    spy = prices[BENCHMARK]
    cache: dict = {}

    def fn(d):
        if d in cache:
            return cache[d]
        d = pd.Timestamp(d)

        def known(k, s):  # only values published by d (observation date + publication lag)
            cut = d - pd.Timedelta(days=MACRO_LAG_DAYS.get(k, 30))
            return s.loc[:cut]

        m = {k: known(k, s) for k, s in macro.items() if len(known(k, s))}
        v = vix.loc[:d]
        view = assess_market(spy.loc[:d], m, float(v.iloc[-1]) if len(v) else None)
        low, high = view.position_range
        cache[d] = {"exposure": (low + high) / 2, "favor": set(view.favor_sectors),
                    "verdict": view.verdict, "stage": view.stage}
        return cache[d]
    return fn


def wrap_regime(base, mode: str):
    """mode: exposure (scale invested fraction only) / sector (sector tilt only) / both."""
    if mode == "none":
        return None

    def fn(d):
        v = dict(base(d))
        v["use_sector"] = mode in ("sector", "both")
        if mode == "sector":
            v["exposure"] = None
        return v
    return fn


def rebalance_days(cal: pd.DatetimeIndex, freq: str) -> set:
    if freq == "weekly":
        return {d for d in cal if d.dayofweek == 4}
    if freq == "biweekly":
        return set([d for d in cal if d.dayofweek == 4][::2])
    if freq == "monthly":
        return set(pd.Series(cal, index=cal).groupby(cal.to_period("M")).max())
    raise ValueError(f"unknown rebalance frequency: {freq}")


# --------------------------------------------------------------------------- engine
def run_backtest(prices: dict, hist: pd.DataFrame, start, end, top_n: int = 15,
                 p: IndicatorParams | None = None, th: Thresholds | None = None,
                 ap: AdviceParams | None = None, modes: dict | None = None,
                 weights: dict | None = None, fee: float = 0.001, slippage: float = 0.0005,
                 use_stop: bool = True, rebalance: str = "weekly", snapshot_fn=None,
                 regime_fn=None, strict: bool = False, sell_rule: str = "state2",
                 events: pd.DataFrame | None = None, fund_pass_fn=None, strict_pass_fn=None) -> dict:
    """strict=True runs the document-faithful rules: entry only when every strict condition
    holds (plus the point-in-time financial thresholds when `fund_pass_fn` is given), positions
    are kept until a sell *event* (`events`, one bool column per signal) fires under `sell_rule`
    ("event_any" = one event, "event_two" = two on the same day), and each new position is sized
    at 1/top_n of equity (so fewer qualifying names simply means more cash).
    `strict_pass_fn(snap, th) -> bool Series` replaces strict_passed; only for ablation
    diagnostics (dropping entry conditions one at a time), the default is the full rule."""
    p = p or IndicatorParams()
    th = th or Thresholds()
    ap = ap or AdviceParams()
    modes = modes or default_modes()
    weights = weights or dict(DEFAULT_WEIGHTS)

    spy = prices[BENCHMARK]
    cal = spy.index[(spy.index >= pd.Timestamp(start)) & (spy.index <= pd.Timestamp(end))]
    reb_days = rebalance_days(cal, rebalance)
    spy_close = spy["Close"]

    # on-the-fly snapshots (tests / ad-hoc use); the experiment runner passes a precomputed panel
    ind_cache = wk_cache = None
    if snapshot_fn is None:
        ind_cache = {tk: compute_daily_indicators(df, p) for tk, df in prices.items()}
        wk_cache = {tk: weekly_macd_above0_series(df["Close"], p) for tk, df in prices.items()}

        def snapshot_fn(d, favor_sectors=None):
            members = universe_at(hist, d) & set(prices)
            return snapshot_at(prices, ind_cache, wk_cache, members, d, p, spy_close)

    cash = 1.0
    pos: dict[str, dict] = {}       # ticker -> {"shares", "cost", "stop"}
    pending = None                  # (picked, stops, exposure) scheduled for the next open
    pending_sells: dict[str, str] = {}  # ticker -> reason, scheduled for the next open
    equity, exposure = {}, {}
    trades: list[dict] = []
    rebalances: list[dict] = []
    prev_picked: set = set()

    def open_on(tk, d):
        r = prices[tk].loc[:d]
        return float(r["Open"].iloc[-1]) if len(r) and r.index[-1] == d else None  # None = no bar that day

    def close_on(tk, d):
        r = prices[tk].loc[:d]
        return float(r["Close"].iloc[-1]) if len(r) else None

    def close_before(tk, d):  # last close strictly before d: known at d's open
        r = prices[tk]["Close"].loc[:d - pd.Timedelta(days=1)]
        return float(r.iloc[-1]) if len(r) else None

    def do_buy(d, tk, value, reason):
        nonlocal cash
        o = open_on(tk, d)
        if o is None or value <= 0:
            return
        price = o * (1 + slippage + fee)
        shares = value / price
        cash -= shares * price
        h = pos.setdefault(tk, {"shares": 0.0, "cost": 0.0, "stop": np.nan})
        h["shares"] += shares
        h["cost"] += shares * price
        trades.append({"date": d, "ticker": tk, "side": "BUY", "shares": shares, "price": price,
                       "value": shares * price, "pnl": 0.0, "reason": reason})

    def do_sell(d, tk, reason, shares=None):
        nonlocal cash
        if tk not in pos:
            return
        o = open_on(tk, d)
        if o is None:
            return
        h = pos[tk]
        shares = h["shares"] if shares is None else min(shares, h["shares"])
        if shares <= 0:
            return
        price = o * (1 - slippage - fee)
        frac = shares / h["shares"]
        cost = h["cost"] * frac
        proceeds = shares * price
        cash += proceeds
        h["shares"] -= shares
        h["cost"] -= cost
        trades.append({"date": d, "ticker": tk, "side": "SELL", "shares": shares, "price": price,
                       "value": proceeds, "pnl": proceeds - cost, "reason": reason})
        if h["shares"] <= 1e-12:
            del pos[tk]

    spy_shares = None
    for i, d in enumerate(cal):
        nd = cal[i + 1] if i + 1 < len(cal) else None  # next trading day = execution day

        # 1) execute what was scheduled for today's open
        for tk, reason in sorted(pending_sells.items()):
            do_sell(d, tk, reason)
        pending_sells = {}
        if pending is not None:
            if pending[0] == "strict":
                _, candidates, expo = pending
                pending = None
                eq_prev = cash + sum(pos[tk]["shares"] * (close_before(tk, d) or 0.0) for tk in pos)
                slot = expo * eq_prev / top_n
                for tk in candidates:
                    if tk not in pos:
                        do_buy(d, tk, slot, "entry")
            else:
                picked, stops, expo = pending
                pending = None
                for tk in list(pos):
                    if tk not in picked:
                        do_sell(d, tk, "rebalance_out")
                # size from yesterday's closes (known at the open), not today's close
                eq_prev = cash + sum(pos[tk]["shares"] * (close_before(tk, d) or 0.0) for tk in pos)
                target = expo * eq_prev / len(picked) if picked else 0.0
                for tk in picked:
                    o = open_on(tk, d)
                    if o is None:
                        continue  # no trading in this name today; it is retried at the next rebalance
                    cur = pos[tk]["shares"] * o if tk in pos else 0.0
                    if cur < target:
                        do_buy(d, tk, target - cur, "rebalance_in")
                    elif cur > target:
                        do_sell(d, tk, "rebalance_trim", shares=pos[tk]["shares"] * (1 - target / cur))
                    if tk in pos:
                        pos[tk]["stop"] = stops.get(tk, np.nan)
            if spy_shares is None:
                o = open_on(BENCHMARK, d)
                if o is not None:
                    spy_shares = 1.0 / (o * (1 + slippage + fee))  # benchmark has its own notional

        # 2) at the close
        eq_close = cash + sum(pos[tk]["shares"] * (close_on(tk, d) or 0.0) for tk in pos)
        equity[d] = eq_close
        exposure[d] = (eq_close - cash) / eq_close if eq_close > 0 else 0.0
        if d in reb_days and nd is not None:
            view = regime_fn(d) if regime_fn is not None else None
            favor = view["favor"] if view is not None and view.get("use_sector") else None
            snap = snapshot_fn(d, favor)
            if snap is not None and not snap.empty:
                if strict:
                    n_universe = len(snap)
                    if fund_pass_fn is not None:      # point-in-time financial thresholds
                        snap = snap[snap.index.isin(fund_pass_fn(d))]
                    passed = snap[(strict_pass_fn or strict_passed)(snap, th)]
                    score = rank_scores(passed, th, weights) if len(passed) else pd.Series(dtype=float)
                    score = score.dropna().sort_values(ascending=False)
                    occupied = set(pos) - set(pending_sells)   # slots taken after tomorrow's sells
                    candidates = [tk for tk in score.index if tk not in occupied][: max(top_n - len(occupied), 0)]
                    pending = ("strict", candidates, 1.0)
                    rebalances.append({"date": d, "n_picks": len(passed), "n_universe": n_universe,
                                       "n_new": len(candidates), "n_held": len(occupied),
                                       "overlap": len(occupied & set(passed.index)) / len(occupied) if occupied else np.nan,
                                       "exposure": 1.0})
                    prev_picked = set(passed.index)
                else:
                    out = run_screen(snap, modes, weights, th, top_n=top_n)
                    adv = advise_all(out["all"], out, th, ap, None)
                    picked = list(out["picked"].index)
                    stops = {tk: float(adv.loc[tk, "stop_ref"]) for tk in picked}
                    expo = view["exposure"] if view is not None and view.get("exposure") is not None else 1.0
                    pending = (picked, stops, expo)
                    for tk in picked:           # no pointless sell + re-buy of the same name at one open
                        pending_sells.pop(tk, None)
                    rebalances.append({"date": d, "n_picks": len(picked), "n_universe": len(snap),
                                       "overlap": len(set(picked) & prev_picked) / len(picked) if picked else np.nan,
                                       "exposure": expo})
                    prev_picked = set(picked)
        for tk in list(pos):
            if pending is not None and not strict and tk in pending[0]:
                continue  # rebalanced today; monitor from tomorrow
            if strict:
                if events is None or (d, tk) not in events.index:
                    continue
                fired = [c for c in events.columns if bool(events.loc[(d, tk), c])]
                need = 2 if sell_rule == "event_two" else 1
                if len(fired) >= need:
                    pending_sells[tk] = " + ".join(fired)
                continue
            row = None
            if ind_cache is not None:
                df_t = prices[tk].loc[:d]
                last = ind_cache[tk].loc[:d].iloc[-1].copy()
                w = wk_cache[tk].loc[:d]
                last["wk_macd_above0"] = bool(w.iloc[-1]) if len(w) else False
                row = pd.Series(snapshot_row(df_t, last, volume_profile(df_t, p.vp_lookback, p.vp_bins), p, spy_close))
            else:
                full = snapshot_fn(d)
                if full is not None and tk in full.index:
                    row = full.loc[tk]
            if row is None:
                continue
            sells = sell_signals(row, th, ap)
            stop = pos[tk]["stop"]
            if len(sells) >= 2:
                pending_sells[tk] = "sell_signals"
            elif use_stop and pd.notna(stop) and row["close"] < stop:
                pending_sells[tk] = "stop"

    # liquidate at the last close for a clean final equity
    last_d = cal[-1]
    for tk in list(pos):
        c = close_on(tk, last_d)
        h = pos.pop(tk)
        cash += h["shares"] * (c if c is not None else 0.0)
    equity[last_d] = cash

    eq = pd.Series(equity).sort_index()
    expo_s = pd.Series(exposure).sort_index()
    spy_eq = spy_shares * spy_close.reindex(eq.index) if spy_shares else pd.Series(np.nan, index=eq.index)
    spy_eq = spy_eq / spy_eq.iloc[0]
    eq = eq / eq.iloc[0]
    # benchmark held at the strategy's own (lagged) exposure: separates stock selection from cash drag
    r_spy = spy_eq.pct_change().fillna(0.0)
    expo_matched = (1 + expo_s.shift(1).fillna(0.0) * r_spy).cumprod()
    reb = pd.DataFrame(rebalances)
    return {"equity": eq, "spy": spy_eq, "spy_exposure_matched": expo_matched, "exposure": expo_s,
            "trades": pd.DataFrame(trades), "rebalances": reb,
            "metrics": compute_metrics(eq, spy_eq, trades, expo_s, reb, expo_matched)}


def _stats(s: pd.Series, ppy: int = 252) -> dict:
    r = s.pct_change().dropna()
    n = len(r)
    total = float(s.iloc[-1] - 1)
    cagr = float(s.iloc[-1] ** (ppy / n) - 1) if n > 0 and s.iloc[-1] > 0 else np.nan
    vol = float(r.std() * np.sqrt(ppy)) if len(r) > 1 else np.nan
    sharpe = float(r.mean() / r.std() * np.sqrt(ppy)) if len(r) > 1 and r.std() > 0 else np.nan
    down = r[r < 0]
    sortino = float(r.mean() / down.std() * np.sqrt(ppy)) if len(down) > 1 and down.std() > 0 else np.nan
    maxdd = float((s / s.cummax() - 1).min())
    return {"total_return": total, "cagr": cagr, "ann_vol": vol, "sharpe": sharpe, "sortino": sortino,
            "max_drawdown": maxdd, "calmar": cagr / abs(maxdd) if maxdd < 0 and cagr else np.nan}


def compute_metrics(eq: pd.Series, spy: pd.Series, trades: list | pd.DataFrame, exposure: pd.Series = None,
                    rebalances: pd.DataFrame = None, expo_matched: pd.Series = None, ppy: int = 252) -> dict:
    t = pd.DataFrame(trades)
    sells = t[t["side"] == "SELL"]["pnl"] if len(t) else pd.Series(dtype=float)
    wins, losses = sells[sells > 0], sells[sells <= 0]
    m = {"strategy": _stats(eq), "spy_buy_hold": _stats(spy)}
    if expo_matched is not None:
        m["spy_exposure_matched"] = _stats(expo_matched)
    m["excess_cagr"] = m["strategy"]["cagr"] - m["spy_buy_hold"]["cagr"]
    m["n_trades"] = int(len(t))
    m["n_sells"] = int(len(sells))
    m["win_rate"] = float(len(wins) / len(sells)) if len(sells) else np.nan
    m["avg_win"] = float(wins.mean()) if len(wins) else 0.0
    m["avg_loss"] = float(losses.mean()) if len(losses) else 0.0
    m["profit_factor"] = float(wins.sum() / abs(losses.sum())) if len(losses) and losses.sum() < 0 else np.inf
    bought = t[t["side"] == "BUY"]["value"].sum() if len(t) else 0.0
    years = len(eq) / ppy
    m["turnover_per_year"] = float(2 * bought / eq.mean() / years) if len(eq) and years > 0 else np.nan
    m["avg_exposure"] = float(exposure.mean()) if exposure is not None and len(exposure) else np.nan
    if rebalances is not None and len(rebalances):
        m["avg_picks"] = float(rebalances["n_picks"].mean())
        m["picks_full_rate"] = float((rebalances["n_picks"] >= rebalances["n_picks"].max()).mean())
        m["avg_overlap"] = float(rebalances["overlap"].dropna().mean()) if rebalances["overlap"].notna().any() else np.nan
    else:
        m["avg_picks"] = m["picks_full_rate"] = m["avg_overlap"] = np.nan
    return m


def main():
    ap = argparse.ArgumentParser(description="Point-in-time backtest of the screener strategy")
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default=str(pd.Timestamp.today().date()))
    ap.add_argument("--top-n", type=int, default=15)
    ap.add_argument("--universe", default="sp500", choices=["sp500", "smoke30"],
                    help="sp500 = historical constituents (Wayback); smoke30 = fixed 30 large caps")
    ap.add_argument("--tickers", default="", help="comma-separated explicit ticker list (overrides --universe)")
    ap.add_argument("--period", default=None, help="yfinance download period (default: 5y for smoke30, max for sp500)")
    ap.add_argument("--rebalance", default="weekly", choices=REBALANCE_FREQS)
    ap.add_argument("--fee", type=float, default=0.001)
    ap.add_argument("--slippage", type=float, default=0.0005)
    ap.add_argument("--no-stop", action="store_true", help="disable the stop-loss sell rule")
    ap.add_argument("--regime", default="none", choices=["none", "exposure", "sector", "both"])
    ap.add_argument("--force-download", action="store_true")
    ap.add_argument("--rebuild-panel", action="store_true")
    ap.add_argument("--run-name", default="run")
    args = ap.parse_args()

    if args.tickers:
        tickers = [t.strip() for t in args.tickers.split(",") if t.strip()]
        hist = pd.DataFrame({"ticker": tickers, "from": pd.to_datetime([args.start] * len(tickers)),
                             "to": [pd.NaT] * len(tickers), "sector": None})
    elif args.universe == "sp500":
        hist = fetch_sp500_history()
        tickers = sorted(set(hist["ticker"]))
    else:
        tickers = SMOKE30
        hist = pd.DataFrame({"ticker": tickers, "from": pd.to_datetime(["2000-01-01"] * len(tickers)),
                             "to": [pd.NaT] * len(tickers), "sector": None})
    args.period = args.period or ("max" if args.universe == "sp500" else "5y")

    print(f"[backtest] loading raw prices for {len(tickers)} tickers (period={args.period})…", flush=True)
    prices = load_backtest_prices(tickers, period=args.period, force=args.force_download)
    print(f"[backtest] {len(prices)} tickers with adjusted prices; window {args.start} ~ {args.end}", flush=True)
    panel = load_or_build_panel(prices, hist, IndicatorParams(), pd.Timestamp(args.start) - pd.Timedelta(days=10),
                                rebuild=args.rebuild_panel)
    snapshot_fn = make_snapshot_fn(panel)

    regime_fn = None
    if args.regime != "none":
        regime_fn = wrap_regime(make_regime_fn(prices, load_macro(), load_vix_history()), args.regime)

    res = run_backtest(prices, hist, args.start, args.end, top_n=args.top_n, fee=args.fee,
                       slippage=args.slippage, use_stop=not args.no_stop, rebalance=args.rebalance,
                       snapshot_fn=snapshot_fn, regime_fn=regime_fn)

    out = OUT_DIR / args.run_name
    out.mkdir(parents=True, exist_ok=True)
    res["equity"].to_frame("strategy").join(res["spy"].to_frame("spy")).join(
        res["spy_exposure_matched"].to_frame("spy_exposure_matched")).join(
        res["exposure"].to_frame("exposure")).to_csv(out / "equity_curve.csv")
    t = res["trades"].copy()
    if len(t):
        t["date"] = t["date"].dt.strftime("%Y-%m-%d")
    t.to_csv(out / "trades.csv", index=False)
    res["rebalances"].to_csv(out / "rebalances.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(res["metrics"], indent=2, default=float))

    m = res["metrics"]
    print(f"\n[backtest] results -> {out}")
    for name in ("strategy", "spy_buy_hold", "spy_exposure_matched"):
        s = m[name]
        print(f"  {name:22s} total {s['total_return']:+.1%}  CAGR {s['cagr']:+.1%}  vol {s['ann_vol']:.1%}  "
              f"sharpe {s['sharpe']:.2f}  maxDD {s['max_drawdown']:.1%}")
    print(f"  avg exposure {m['avg_exposure']:.0%}  avg picks/rebalance {m['avg_picks']:.1f}  "
          f"week-over-week overlap {m['avg_overlap']:.0%}  turnover/yr {m['turnover_per_year']:.0%}")
    print(f"  trades {m['n_trades']} (sells {m['n_sells']})  win rate {m['win_rate']:.0%}  "
          f"profit factor {m['profit_factor']:.2f}")


if __name__ == "__main__":
    main()
