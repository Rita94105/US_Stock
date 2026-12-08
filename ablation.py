"""Ablation and attribution: WHY the default rules trail SPY (diagnostics only, not a search).

experiments.py already answers "which setting changes the result" (83 configs, walk-forward).
This script takes the default configuration apart and accounts for its gap to SPY:

  1. gap decomposition   SPY -> SPY held at the strategy's own exposure (cash drag) -> gross stock
                         selection (no fees, no slippage) -> net. Annualised log growth is additive,
                         so the three parts sum exactly to the total gap.
  2. benchmark           cap-weighted SPY vs an equal-weight index of the point-in-time universe
                         (the strategy is equal weight, SPY is cap weight).
  3. condition ablation  each hard condition switched off / demoted to scoring, every hard condition
                         demoted, scoring removed, no conditions at all (pure 3-month relative
                         strength), monthly rebalance.
  4. exits               P&L and holding period by exit reason (dropped from the new top-n list /
                         two weak states / stop), and which weak states fired.
  5. signal power        among the stocks that pass the other four hard conditions, do those passing
                         condition k earn more over the next 5 / 10 / 21 days than those failing it?
  6. yearly table.

Every variant is a one-factor change of the default or a zero-cost control. Nothing is selected
here, so this adds no candidate strategy to the trial count in VALIDATION_PLAN.md.

Usage:
    python ablation.py                     # ~16 backtests, a few minutes; writes backtest/output/ablation/
    python ablation.py --start 2024-01-01
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import OUT_DIR, load_or_build_panel, make_snapshot_fn, run_backtest
from experiments import Config, dm_excess_test
from screener.advice import AdviceParams, sell_signals
from screener.backtest_data import BENCHMARK, fetch_sp500_history, load_backtest_prices
from screener.indicators import IndicatorParams
from screener.screen import CONDITIONS, DEFAULT_WEIGHTS, HARD, OFF, Thresholds

OUT = OUT_DIR / "ablation"
HARD_KEYS = [c.key for c in CONDITIONS if c.default == HARD]
HARD_LABELS = {c.key: c.label for c in CONDITIONS if c.default == HARD}
CONDITION_COLS = ["dif", "dea", "close", "vwma", "mfi", "aroon_up", "rsi"]   # used by the hard conditions
FWD_HORIZONS = (5, 10, 21)
RSI_BINS = [-np.inf, 50, 60, 70, 80, np.inf]


# --------------------------------------------------------------------------- 3. variants
def variants() -> list[tuple[str, dict]]:
    """(name, keyword arguments to run_backtest). Each is a one-factor change of the default."""
    out = [("baseline", {}),
           ("gross_no_cost", {"fee": 0.0, "slippage": 0.0})]
    for k in HARD_KEYS:
        out.append((f"off_{k}", {"modes": Config(hard_off=(k,)).modes()}))
        out.append((f"score_{k}", {"modes": Config(hard_to_score=(k,)).modes()}))
    out += [("all_hard_to_score", {"modes": Config(all_score=True).modes()}),
            ("hard_only_no_score", {"modes": Config(no_score=True).modes()}),
            # every condition off: run_screen then ranks by rs_3m, i.e. pure 3-month relative strength
            ("no_conditions_momentum", {"modes": {c.key: OFF for c in CONDITIONS}}),
            ("monthly", {"rebalance": "monthly"})]
    assert len({n for n, _ in out}) == len(out)
    return out


def run_variant(prices: dict, snapshot_fn, start, end, **kw) -> dict:
    return run_backtest(prices, None, start, end, th=Thresholds(), ap=AdviceParams(),
                        weights=dict(DEFAULT_WEIGHTS), snapshot_fn=snapshot_fn, **kw)


def variant_row(name: str, res: dict, bench: dict[str, pd.Series]) -> dict:
    m = res["metrics"]
    r = res["equity"].pct_change()
    row = {"name": name, "cagr": m["strategy"]["cagr"], "sharpe": m["strategy"]["sharpe"],
           "max_drawdown": m["strategy"]["max_drawdown"], "avg_exposure": m["avg_exposure"],
           "turnover_per_year": m["turnover_per_year"], "avg_picks": m["avg_picks"],
           "avg_overlap": m["avg_overlap"], "n_trades": m["n_trades"], "win_rate": m["win_rate"],
           "profit_factor": m["profit_factor"]}
    for label, b in bench.items():
        row[f"dm_p_vs_{label}"] = dm_excess_test(r, b)["p_hac"]
    return row


# --------------------------------------------------------------------------- 1. gap decomposition
def loss_decomposition(net: dict, gross: dict) -> dict:
    """Split the default configuration's gap to SPY into cash drag, stock selection and cost.

    Sizes are proportional to equity, so removing costs leaves every decision unchanged; the gap
    measured in annualised log growth is therefore exactly
        total = (SPY at exposure - SPY) + (gross strategy - SPY at exposure) + (net - gross).
    A negative part is a drag (the strategy is behind at that step).
    When the net result carries its exposure series, the cash drag is split once more into what the
    average cash share alone would cost (SPY held at the constant average exposure) and the rest,
    which comes from WHEN the cash is held."""
    g = lambda c: float(np.log1p(c))
    ms, mg = net["metrics"], gross["metrics"]
    spy = g(ms["spy_buy_hold"]["cagr"])
    spy_expo = g(ms["spy_exposure_matched"]["cagr"])
    g_sel = g(mg["strategy"]["cagr"])
    n_sel = g(ms["strategy"]["cagr"])
    parts = {"cash_drag": spy_expo - spy, "stock_selection": g_sel - spy_expo, "trading_cost": n_sel - g_sel}
    total = n_sel - spy
    cagr = {"spy": ms["spy_buy_hold"]["cagr"], "spy_at_exposure": ms["spy_exposure_matched"]["cagr"],
            "strategy_gross": mg["strategy"]["cagr"], "strategy_net": ms["strategy"]["cagr"]}
    if "exposure" in net and "spy" in net:
        r = net["spy"].pct_change().fillna(0.0)
        held = net["exposure"].shift(1).fillna(0.0)      # same lag as the engine's exposure-matched SPY
        const = (1 + held.mean() * r).cumprod()
        c = float(const.iloc[-1] ** (252 / len(const)) - 1)
        cagr["spy_at_average_exposure"] = c
        parts["cash_level"] = g(c) - spy
        parts["cash_timing"] = spy_expo - g(c)
    shares = {k: (v / total if total != 0 else np.nan) for k, v in parts.items()}
    return {"cagr": cagr, "gap_log": parts, "total": total,
            "residual": total - (parts["cash_drag"] + parts["stock_selection"] + parts["trading_cost"]),
            "share_of_gap": shares}


# --------------------------------------------------------------------------- 2. equal-weight benchmark
def equal_weight_index(prices: dict, hist: pd.DataFrame | None, start, end=None) -> pd.Series:
    """Daily-rebalanced, equal-weight, cost-free index of the point-in-time members (no benchmark
    ticker). A member's return on a day it did not trade is carried from its last close."""
    cal = prices[BENCHMARK].index
    cal = cal[(cal >= pd.Timestamp(start)) & (cal <= pd.Timestamp(end))]
    members = [tk for tk in prices if tk != BENCHMARK]
    if not members:
        return pd.Series(1.0, index=cal)
    closes = pd.DataFrame({tk: prices[tk]["Close"] for tk in members}).reindex(cal).ffill()
    r = closes.pct_change().to_numpy(float)
    if hist is None:
        mask = np.ones(r.shape, dtype=bool)
    else:
        h = hist.set_index("ticker").reindex(members)
        d = cal.to_numpy()[:, None]
        frm = pd.to_datetime(h["from"]).to_numpy()[:, None].T
        to = pd.to_datetime(h["to"]).to_numpy()[:, None].T
        mask = ((np.isnat(frm) | (frm <= d)) & (np.isnat(to) | (to >= d)))
    valid = mask & ~np.isnan(r)
    n = valid.sum(axis=1)
    mean = np.divide(np.where(valid, r, 0.0).sum(axis=1), n, out=np.zeros(len(cal)), where=n > 0)
    return pd.Series(np.cumprod(1.0 + mean), index=cal)


# --------------------------------------------------------------------------- 4. exits
def exit_stats(trades: pd.DataFrame, cal: pd.DatetimeIndex) -> tuple[pd.DataFrame, dict]:
    """(P&L and holding period by exit reason, overall trade statistics).

    The holding period of a sell is the number of trading days since the position in that ticker
    was OPENED (its first buy after being flat). Every weekly rebalance tops the positions up, so
    'days since the last buy' would never exceed one week and says nothing about how long a
    position is actually held. A partial sell is counted at its own day."""
    pos = {d: i for i, d in enumerate(cal)}
    if trades is None or not len(trades):
        return pd.DataFrame(), {"n_sells": 0}
    has_shares = "shares" in trades.columns
    shares: dict[str, float] = {}
    opened: dict[str, pd.Timestamp] = {}
    hold: dict[int, int] = {}
    for i, t in enumerate(trades.itertuples()):
        if t.side == "BUY":
            if shares.get(t.ticker, 0.0) <= 0.0 or not has_shares:
                opened[t.ticker] = t.date
            shares[t.ticker] = shares.get(t.ticker, 0.0) + (t.shares if has_shares else 1.0)
        elif t.ticker in opened and t.date in pos and opened[t.ticker] in pos:
            hold[i] = pos[t.date] - pos[opened[t.ticker]]
            shares[t.ticker] -= t.shares if has_shares else shares[t.ticker]
            if shares[t.ticker] <= 1e-12:
                shares.pop(t.ticker)
    tr = trades.copy()
    tr["hold_days"] = pd.Series(hold)
    sells = tr[tr["side"] == "SELL"].copy()
    if not len(sells):
        return pd.DataFrame(), {"n_sells": 0}
    sells["pnl_pct"] = sells["pnl"] / sells["value"]
    g = sells.groupby("reason")
    table = pd.DataFrame({"n_sells": g.size(), "value": g["value"].sum(), "pnl": g["pnl"].sum(),
                          "mean_pnl_pct": g["pnl_pct"].mean(),
                          "hold_days_mean": g["hold_days"].mean()}).sort_values("value", ascending=False)
    table["share_of_sell_value"] = table["value"] / table["value"].sum()
    h = sells["hold_days"].dropna()
    years = len(cal) / 252
    overall = {"n_buys": int((tr["side"] == "BUY").sum()), "n_sells": int(len(sells)),
               "sells_per_year": float(len(sells) / years) if years else np.nan,
               "hold_days_mean": float(h.mean()) if len(h) else np.nan,
               "hold_days_median": float(h.median()) if len(h) else np.nan,
               "share_sold_within_5d": float((h <= 5).mean()) if len(h) else np.nan,
               "share_sold_within_21d": float((h <= 21).mean()) if len(h) else np.nan,
               "share_sold_within_63d": float((h <= 63).mean()) if len(h) else np.nan,
               "mean_pnl_pct": float(sells["pnl_pct"].mean())}
    return table, overall


def _state_label(s: str) -> str:
    """Drop the price from '收盤價跌破籌碼峰支撐（VAL 123.45）' so the states can be summed."""
    return re.sub(r"（(VAL|POC) [0-9.]+）", "", s)


def exit_signal_counts(trades: pd.DataFrame, panel: pd.DataFrame, th: Thresholds, ap: AdviceParams,
                       cal: pd.DatetimeIndex, reason: str = "sell_signals") -> pd.DataFrame:
    """Which weak states fired on the day before each 'two weak states' exit (the engine sells at
    the next open). Each exit can contribute to more than one state."""
    pos = {d: i for i, d in enumerate(cal)}
    empty = pd.DataFrame(columns=["state", "count", "share_of_exits"])
    if trades is None or not len(trades):
        return empty
    sel = trades[(trades["side"] == "SELL") & (trades["reason"] == reason)]
    counts: dict[str, int] = {}
    n_exits, n_states = 0, []
    for d, g in sel.groupby("date"):
        i = pos.get(d)
        if i is None or i == 0 or d not in panel.index.get_level_values("date"):
            continue
        snap = panel.xs(cal[i - 1])
        for tk in g["ticker"]:
            if tk not in snap.index:
                continue
            fired = sell_signals(snap.loc[tk], th, ap)
            n_exits += 1
            n_states.append(len(fired))
            for s in fired:
                s = _state_label(s)
                counts[s] = counts.get(s, 0) + 1
    if not counts:
        return empty
    out = pd.DataFrame({"state": list(counts), "count": list(counts.values())})
    out["share_of_exits"] = out["count"] / n_exits
    out.attrs["n_exits"] = n_exits
    out.attrs["n_states_mean"] = float(np.mean(n_states)) if n_states else np.nan
    return out.sort_values("count", ascending=False).reset_index(drop=True)


REASON_LABELS = {"rebalance_out": "下一次篩選時不在前幾名", "sell_signals": "出現兩個轉弱狀態",
                 "stop": "跌破停損參考價", "rebalance_trim": "再平衡時減碼"}


def post_exit_returns(trades: pd.DataFrame, prices: dict, cal: pd.DatetimeIndex, horizons=FWD_HORIZONS,
                      group=None) -> pd.DataFrame:
    """What the SOLD stocks did after the sale, per exit group.

    For every sell: the return from the execution day's open (where the sale happened) to the
    close h trading days later, minus SPY's return over the same days. A positive number means
    the sold stock went on to beat SPY, i.e. selling it cost money compared with keeping it.
    Rows = exit group (the trade `reason`, or `group(reason)`), columns = horizons."""
    pos = {d: i for i, d in enumerate(cal)}
    spy = prices[BENCHMARK]
    sells = trades[trades["side"] == "SELL"] if trades is not None and len(trades) else pd.DataFrame()
    acc: dict = {}
    for tr in sells.itertuples():
        i, df = pos.get(tr.date), prices.get(tr.ticker)
        if i is None or df is None:
            continue
        g = group(tr.reason) if group else tr.reason
        for h in horizons:
            j = i + h
            if j >= len(cal):
                continue
            stock_open, stock_close = df["Open"].loc[:tr.date], df["Close"].loc[:cal[j]]
            spy_open, spy_close = spy["Open"].loc[:tr.date], spy["Close"].loc[:cal[j]]
            if not min(len(stock_open), len(stock_close), len(spy_open), len(spy_close)):
                continue
            acc.setdefault((g, h), []).append(stock_close.iloc[-1] / stock_open.iloc[-1]
                                              - spy_close.iloc[-1] / spy_open.iloc[-1])
    out = pd.DataFrame({f"{h} 日": {g: float(np.mean(v)) for (g, hh), v in acc.items() if hh == h}
                        for h in horizons})
    out.insert(0, "n_sells", pd.Series({g: len(v) for (g, h), v in acc.items() if h == horizons[0]}))
    return out.rename_axis("reason").reset_index()


# --------------------------------------------------------------------------- 5. signal power
class _Cols(dict):
    """Column view of a wide frame: the condition lambdas only do s["col"] > 0 style indexing."""
    def __getitem__(self, key):
        return dict.__getitem__(self, key)


def _masked_mean(x: np.ndarray, mask: np.ndarray):
    """Row means of x over the True cells of mask (NaN in x never counts)."""
    x = np.where(mask, x, np.nan)
    n = (~np.isnan(x)).sum(axis=1)
    mean = np.divide(np.nansum(x, axis=1), n, out=np.full(len(x), np.nan), where=n > 0)
    return mean, n


def condition_power(met: dict, excess: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(power table, funnel).

    met:    condition key -> bool DataFrame (dates x tickers), True = condition met
    excess: horizon -> DataFrame (dates x tickers), forward return minus SPY's over the same days
    For every condition the comparison is made only among the stocks that meet all the OTHER
    conditions, so it measures what the condition adds on top of the rest of the screen."""
    keys = list(met)
    M = {k: met[k].to_numpy(bool) for k in keys}
    all_met = np.logical_and.reduce(list(M.values())) if keys else None
    rows = []
    for k in keys:
        others = np.logical_and.reduce([M[j] for j in keys if j != k]) if len(keys) > 1 else np.ones_like(all_met)
        for h, ex in excess.items():
            x = ex.to_numpy(float)
            p, n_pass = _masked_mean(x, others & M[k])
            f, n_fail = _masked_mean(x, others & ~M[k])
            both = ~np.isnan(p) & ~np.isnan(f)
            d = p[both] - f[both]
            sd = d.std(ddof=1) if len(d) > 1 else 0.0
            # pass / fail means are taken over the same dates as the spread, so spread = pass - fail
            rows.append({"condition": k, "horizon": h,
                         "pass_rate_within_others": float((n_pass / np.maximum(n_pass + n_fail, 1)).mean()),
                         "avg_pass": float(n_pass.mean()), "avg_fail": float(n_fail.mean()),
                         "excess_pass": float(p[both].mean()) if both.any() else np.nan,
                         "excess_fail": float(f[both].mean()) if both.any() else np.nan,
                         "spread": float(d.mean()) if len(d) else np.nan,
                         "t_stat": float(d.mean() / (sd / np.sqrt(len(d)))) if len(d) > 1 and sd > 0 else np.nan,
                         "n_dates": int(both.sum())})
    power = pd.DataFrame(rows)
    n_names = M[keys[0]].shape[1] if keys else 0
    funnel = pd.DataFrame({"condition": keys + ["all_hard"],
                           "pass_rate": [float(M[k].mean(axis=1).mean()) for k in keys]
                           + ([float(all_met.sum(axis=1).mean() / n_names)] if keys else []),
                           "avg_passing": [float(M[k].sum(axis=1).mean()) for k in keys]
                           + ([float(all_met.sum(axis=1).mean())] if keys else [])})
    return power, funnel


def bucket_table(mask: np.ndarray, values: np.ndarray, x: np.ndarray, bins: list) -> pd.DataFrame:
    """Mean of x and share of names in each bucket of `values`, over the True cells of `mask`.
    Each date is weighted equally (the mean of the per-date means)."""
    total = int(mask.sum())
    rows = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        b = mask & (values >= lo) & (values < hi)
        m, _ = _masked_mean(x, b)
        ok = ~np.isnan(m)
        rows.append({"bucket": f"[{lo:g}, {hi:g})", "share": b.sum() / total if total else np.nan,
                     "excess": float(m[ok].mean()) if ok.any() else np.nan, "n_dates": int(ok.sum())})
    return pd.DataFrame(rows)


def wide_conditions(panel: pd.DataFrame, th: Thresholds, dates: pd.DatetimeIndex) -> dict:
    """Wide (dates x tickers) views of the hard conditions, close and RSI on the given trading days.
    `dates` must be consecutive trading days: forward returns are counted in rows."""
    by_key = {c.key: c for c in CONDITIONS}
    cols = _Cols({c: panel[c].unstack().reindex(dates) for c in CONDITION_COLS})
    met = {k: by_key[k].fn(cols, th).astype(bool) for k in HARD_KEYS}   # NaN compares False, as in the engine
    return {"met": met, "close": cols["close"].ffill(), "rsi": cols["rsi"]}


def forward_excess(close: pd.DataFrame, spy_close: pd.Series, horizons=FWD_HORIZONS) -> dict:
    """Forward return minus SPY's forward return over the same number of rows (trading days)."""
    s = spy_close.reindex(close.index).ffill()
    spy_fwd = {h: s.shift(-h) / s - 1 for h in horizons}
    return {h: (close.shift(-h) / close - 1).sub(spy_fwd[h], axis=0) for h in horizons}


def exposure_before(res: dict, spy: pd.DataFrame) -> tuple[float, float]:
    """(mean invested fraction at the close before SPY rose, before SPY fell). If the first number
    is the smaller one, the strategy tends to hold less right before up days."""
    d = pd.DataFrame({"e": res["exposure"].shift(1),
                      "r": spy["Close"].reindex(res["exposure"].index).pct_change()}).dropna()
    return float(d.loc[d["r"] > 0, "e"].mean()), float(d.loc[d["r"] < 0, "e"].mean())


# --------------------------------------------------------------------------- 6. yearly
def yearly(returns: dict[str, pd.Series]) -> pd.DataFrame:
    return pd.DataFrame({k: v.groupby(v.index.year).apply(lambda x: (1 + x).prod() - 1)
                         for k, v in returns.items()})


# --------------------------------------------------------------------------- report
def _pct(x, digits=1):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:+.{digits}%}"


def _frac(x, digits=0):
    """A proportion without sign (0.88 -> 88%)."""
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x * 100:.{digits}f}%"


def _num(x, digits=2):
    return "—" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{digits}f}"


def _table(df: pd.DataFrame, fmt: dict, cols: list | None = None) -> str:
    cols = cols or list(df.columns)
    head = "| " + " | ".join(str(c) for c in cols) + " |"
    sep = "|" + "|".join("---" for _ in cols) + "|"
    # read cell by cell: iterrows() upcasts mixed rows to float (years would print as 2021.0)
    body = ["| " + " | ".join(fmt.get(c, str)(df[c].iloc[i]) for c in cols) + " |" for i in range(len(df))]
    return "\n".join([head, sep] + body)


SHORT_LABELS = {"macd_trend": "MACD 趨勢", "close_gt_vwma": "價格高於 VWMA", "mfi_gt50": "MFI > 50",
                "aroon_up": "Aroon-Up > 70", "rsi_lt70": "RSI < 70"}
VARIANT_LABELS = {"baseline": "預設", "gross_no_cost": "預設，不計手續費與滑價",
                  "all_hard_to_score": "五個必要條件全部改為計分", "hard_only_no_score": "只留必要條件，不計分",
                  "no_conditions_momentum": "不使用任何條件（只依近 3 個月相對強度取前幾名）",
                  "monthly": "改為每月篩選一次"}


def variant_label(name: str) -> str:
    if name in VARIANT_LABELS:
        return VARIANT_LABELS[name]
    for pre, fmt in (("off_", "拿掉「{}」"), ("score_", "「{}」改為計分")):
        if name.startswith(pre):
            return fmt.format(SHORT_LABELS[name[len(pre):]])
    return name


def build_report(ctx: dict) -> str:
    dec, ov, spy_cagr = ctx["decomposition"], ctx["overall"], ctx["spy_cagr"]
    share, gl = dec["share_of_gap"], dec["gap_log"]
    L = [f"# 消融與歸因分析：預設規則為什麼輸給 SPY", "",
         f"- 期間：{ctx['start']} ~ {ctx['end']}；股票池：S&P 500 歷史成分股（{ctx['n_tickers']} 檔有價格）",
         "- 所有數字來自預設原型版（每週五篩選、5 個必要條件、計分取前 15 檔、等權重、2 個轉弱狀態或跌破停損即賣出）。",
         "- 本文件只做診斷，沒有挑選任何新的設定。", "",
         "## 1. 總落差拆解", "",
         "以年化對數報酬計算，各段落差可以精確相加（一般的年化報酬率不能直接相加）。", ""]
    c = dec["cagr"]
    rows = [{"step": "買入持有 SPY", "cagr": c["spy"], "gap": np.nan, "share": np.nan}]
    if "cash_level" in gl:
        rows.append({"step": "SPY，固定只持有策略的平均投入比例", "cagr": c["spy_at_average_exposure"],
                     "gap": gl["cash_level"], "share": share["cash_level"]})
        rows.append({"step": "SPY，按策略每天的實際投入比例", "cagr": c["spy_at_exposure"],
                     "gap": gl["cash_timing"], "share": share["cash_timing"]})
    else:
        rows.append({"step": "SPY，按策略每天的實際投入比例", "cagr": c["spy_at_exposure"],
                     "gap": gl["cash_drag"], "share": share["cash_drag"]})
    rows += [{"step": "策略，不計手續費與滑價（純選股）", "cagr": c["strategy_gross"],
              "gap": gl["stock_selection"], "share": share["stock_selection"]},
             {"step": "策略，計入手續費與滑價（預設）", "cagr": c["strategy_net"],
              "gap": gl["trading_cost"], "share": share["trading_cost"]}]
    L += [_table(pd.DataFrame(rows),
                 {"step": str, "cagr": _pct, "gap": lambda x: "—" if np.isnan(x) else f"{x * 100:+.1f}",
                  "share": lambda x: "—" if np.isnan(x) else f"{x:.0%}"}, ["step", "cagr", "gap", "share"]),
          "",
          "「落差」欄：每一步相對上一步少了多少（年化對數報酬 ×100，負數代表落後）。「佔比」欄：該步驟佔總落差的比例。", "",
          f"合計落差 {dec['total'] * 100:+.1f}。", "",
          f"「持有現金的時機」的直接量測：SPY 上漲的日子，前一天收盤的平均投入比例是 {ctx['expo_before'][0]:.1%}；"
          f"SPY 下跌的日子是 {ctx['expo_before'][1]:.1%}。投入比例偏低的日子，SPY 的報酬平均較高。", "",
          "## 2. 基準：市值加權（SPY）與等權重", "",
          "策略是等權重持有約 15 檔，SPY 是市值加權。下表另列出成分股的等權重指數（每日再平衡、不計成本），"
          "用來區分「選股不好」與「大型股表現特別好」。", ""]
    b = ctx["bench"]
    L += [_table(b, {"name": str, "cagr": lambda x: _pct(x), "sharpe": lambda x: _num(x),
                     "max_drawdown": lambda x: _pct(x), "dm_p_vs_strategy": lambda x: _num(x, 3)}), "",
          "「差異檢定 p 值」：策略相對該基準的每日報酬差是否大於 0（HAC 檢定）；越接近 1 代表越確定落後。", "",
          "## 3. 逐條件消融", "",
          "每一列只改變一個地方，其餘與預設相同。最後兩欄是「相對 SPY 報酬差大於 0」與「相對等權重指數報酬差大於 0」的檢定 p 值。", ""]
    v = ctx["variants"].copy()
    v["label"] = v["name"].map(variant_label)
    L += [_table(v, {"label": str, "cagr": _pct, "d_cagr": lambda x: f"{x * 100:+.1f}", "sharpe": lambda x: _num(x),
                     "max_drawdown": _pct, "avg_exposure": _frac,
                     "turnover_per_year": lambda x: f"{x:.0f}x", "avg_overlap": _frac,
                     "win_rate": _frac, "profit_factor": _num,
                     "dm_p_vs_spy": lambda x: _num(x, 3), "dm_p_vs_ew": lambda x: _num(x, 3)},
               ["label", "cagr", "d_cagr", "sharpe", "max_drawdown", "avg_exposure", "turnover_per_year", "avg_overlap",
                "win_rate", "profit_factor", "dm_p_vs_spy", "dm_p_vs_ew"]),
          "",
          "「年化差異」：相對預設版的年化報酬差（百分點）。「名單重疊」：本次與上次篩選名單的重疊比例，越低代表換股越頻繁。", "",
          "## 4. 出場原因與持有期間", ""]
    e = ctx["exits"]
    L += [_table(e, {"reason": str, "n_sells": str, "share_of_sell_value": _frac,
                     "pnl_pct_of_value_gross": lambda x: _pct(x, 2), "pnl_pct_of_value": lambda x: _pct(x, 2),
                     "hold_days_mean": lambda x: _num(x, 1)},
               ["reason", "n_sells", "share_of_sell_value", "pnl_pct_of_value_gross", "pnl_pct_of_value", "hold_days_mean"]),
          "",
          "「損益率（不計成本）」與「損益率（計成本）」：該類賣出的損益合計除以賣出金額，兩者的差是交易成本。"
          "「平均持有」：自該部位建立以來的交易日數。", "",
          f"- 平均持有 {ov['hold_days_mean']:.1f} 個交易日（中位數 {ov['hold_days_median']:.0f} 天），"
          f"每年賣出約 {ov['sells_per_year']:.0f} 次。",
          f"- {ov['share_sold_within_5d']:.0%} 的賣出發生在建立部位後 5 個交易日內，"
          f"{ov['share_sold_within_21d']:.0%} 在 21 個交易日內"
          + (f"，{ov['share_sold_within_63d']:.0%} 在 63 個交易日內。" if ov['share_sold_within_21d'] < 1 else "。"),
          f"- 每次賣出的交易成本約 {ov['cost_per_sell_pct']:.2%}（不計成本的損益率減去計成本的損益率）。",
          f"- 每年買賣金額平均約為資金的 {ov['traded_value_per_year']:.0f} 倍；預設每次買進與賣出各付 0.15%（手續費 0.10% 加滑價 0.05%）。", "",
          "賣出之後，被賣掉的股票表現如何（從賣出當天的開盤價算起，扣除同期間 SPY 的報酬）：", ""]
    pe = ctx["post_exit"]
    L += [_table(pe, {"reason": str, "n_sells": str, **{c: (lambda x: _pct(x, 2)) for c in pe.columns if c.endswith(" 日")}}),
          "",
          "正數代表被賣掉的股票之後漲得比 SPY 多，也就是賣出反而少賺；負數代表賣出是對的。", ""]
    s = ctx["exit_signals"]
    if len(s):
        L += ["觸發「兩個轉弱狀態」賣出的狀態（一次賣出可能同時含有多個狀態，比例加總超過 100%）：", "",
              _table(s, {"state": str, "count": str, "share_of_exits": _frac}), ""]
    L += ["## 5. 條件本身有沒有鑑別力", "",
          "在每個篩選日，只看「通過其他四個必要條件」的股票，比較通過與未通過某一條件的股票，之後 5 / 10 / 21 個交易日的報酬"
          "（扣除同期間 SPY 的報酬）。每個篩選日等權重。「差異檢定 t 值」衡量通過組減未通過組的差異是否穩定"
          "（絕對值小於 2 通常視為沒有差別）。", ""]
    p = ctx["power"]
    L += [_table(p, {"condition": lambda k: SHORT_LABELS.get(k, k), "horizon": lambda x: f"{x} 日",
                     "pass_rate_within_others": _frac, "avg_pass": lambda x: _num(x, 1), "avg_fail": lambda x: _num(x, 1),
                     "excess_pass": _pct, "excess_fail": _pct,
                     "spread": lambda x: _pct(x, 2), "t_stat": lambda x: _num(x, 2), "n_dates": str}), "",
          "各條件在每週五全部成分股中的通過比例：", "",
          _table(ctx["funnel"], {"condition": lambda k: "五個條件全部通過" if k == "all_hard" else SHORT_LABELS.get(k, k),
                                  "pass_rate": _frac, "avg_passing": lambda x: _num(x, 1)}), "",
          f"通過全部五個條件的股票平均有 {ctx['avg_passing']:.0f} 檔，策略從中取前 {ctx['top_n']} 檔。"
          f"如果是在這些股票中隨機挑選，相鄰兩次名單的重疊比例期望值是 {ctx['top_n']} / {ctx['avg_passing']:.0f} = "
          f"{ctx['top_n'] / ctx['avg_passing']:.0%}。", "",
          "RSI 分組（同樣只看通過其他四個必要條件的股票；之後 21 個交易日的超額報酬）：", "",
          _table(ctx["rsi_buckets"], {"bucket": str, "share": _frac, "excess": _pct}), "",
          "## 6. 每年度報酬", ""]
    y = ctx["yearly"]
    ycols = list(y.columns)
    L += [_table(y.reset_index().rename(columns={"index": "year"}).assign(year=lambda d: d["year"].astype(int)),
                 {"year": str, **{k: _pct for k in ycols}}), "",
          "## 限制", "",
          "- 81 檔已下市的成分股沒有價格資料，股票池與等權重指數都不含這些股票，結果仍可能偏樂觀。",
          "- 等權重指數每日再平衡、不計成本，是一個參考基準，不是可執行的策略。",
          "- 「條件鑑別力」用的是未來報酬，目的在診斷條件有沒有分辨能力，不是進出策略；"
          "各組的股票數目會隨日期變動，t 值只反映跨日期的穩定程度。",
          "- 所有分析都在 2021–2026 這批已經看過的資料上進行，結論只適用於解釋這段期間的結果。", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description="Ablation and attribution of the default configuration's gap to SPY")
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default=str(pd.Timestamp.today().date()))
    ap.add_argument("--top-n", type=int, default=15)
    ap.add_argument("--rebuild-panel", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    hist = fetch_sp500_history()
    tickers = sorted(set(hist["ticker"]))
    prices = load_backtest_prices(tickers, period="max")
    print(f"[ablation] {len(prices) - 1} tickers with prices", flush=True)
    panel = load_or_build_panel(prices, hist, IndicatorParams(), pd.Timestamp(args.start) - pd.Timedelta(days=10),
                                rebuild=args.rebuild_panel)
    snapshot_fn = make_snapshot_fn(panel)
    spy = prices[BENCHMARK]
    cal = spy.index[(spy.index >= pd.Timestamp(args.start)) & (spy.index <= pd.Timestamp(args.end))]
    fridays = cal[cal.dayofweek == 4]
    th, adv = Thresholds(), AdviceParams()

    # ---- benchmarks
    ew = equal_weight_index(prices, hist, args.start, args.end)

    # ---- variants (3)
    results, rows = {}, []
    t0 = time.time()
    for name, kw in variants():
        res = run_variant(prices, snapshot_fn, args.start, args.end, top_n=args.top_n, **kw)
        results[name] = res
        bench = {"spy": res["spy"].pct_change(), "ew": ew.pct_change()}
        rows.append(variant_row(name, res, bench))
        print(f"[ablation] {name:26s} CAGR {res['metrics']['strategy']['cagr']:+.1%}  "
              f"Sharpe {res['metrics']['strategy']['sharpe']:.2f}  [{time.time() - t0:.0f}s]", flush=True)
    var = pd.DataFrame(rows)
    base, gross = results["baseline"], results["gross_no_cost"]
    var["d_cagr"] = var["cagr"] - float(var.loc[var["name"] == "baseline", "cagr"].iloc[0])
    var.to_csv(OUT / "condition_ablation.csv", index=False)

    # ---- 1
    dec = loss_decomposition(base, gross)
    spy_r = base["spy"].pct_change()
    strat_r = base["equity"].pct_change()
    m = base["metrics"]

    def stats(s):
        return {"cagr": float(s.iloc[-1] ** (252 / len(s)) - 1), "sharpe": float(s.pct_change().mean() / s.pct_change().std() * np.sqrt(252)),
                "max_drawdown": float((s / s.cummax() - 1).min())}

    bench = pd.DataFrame([
        {"name": "策略（預設，計成本）", **stats(base["equity"]),
         "dm_p_vs_strategy": np.nan},
        {"name": "策略（不計成本）", **stats(gross["equity"]), "dm_p_vs_strategy": np.nan},
        {"name": "SPY（市值加權，買入持有）", **stats(base["spy"]),
         "dm_p_vs_strategy": dm_excess_test(strat_r, spy_r)["p_hac"]},
        {"name": "成分股等權重指數", **stats(ew),
         "dm_p_vs_strategy": dm_excess_test(strat_r, ew.pct_change())["p_hac"]}])
    bench.to_csv(OUT / "benchmarks.csv", index=False)

    # ---- 4
    exits_net, overall = exit_stats(base["trades"], cal)
    exits_gross, _ = exit_stats(gross["trades"], cal)
    e = exits_net.reset_index().rename(columns={"reason": "reason_label"})
    e["reason"] = e["reason_label"].map({"rebalance_out": f"下一次篩選時不在前 {args.top_n} 名",
                                         "sell_signals": "出現兩個轉弱狀態", "stop": "跌破停損參考價",
                                         "rebalance_trim": "再平衡時減碼"}).fillna(e["reason_label"])
    e["pnl_gross"] = e["reason_label"].map(exits_gross["pnl"])
    e["value_gross"] = e["reason_label"].map(exits_gross["value"])
    with np.errstate(invalid="ignore", divide="ignore"):
        e["pnl_pct_of_value_gross"] = e["pnl_gross"] / e["value_gross"]
    # exits_net is indexed by reason; align on that index, not on the row number
    e["pnl_pct_of_value"] = (exits_net["pnl"] / exits_net["value"]).reindex(e["reason_label"]).to_numpy()
    e.to_csv(OUT / "exit_reasons.csv", index=False)
    overall["cost_per_sell_pct"] = float(e["pnl_gross"].sum() / e["value_gross"].sum()
                                          - e["pnl"].sum() / e["value"].sum())
    # turnover in the same unit as the engine's metric: traded value per year relative to the
    # average equity (trade values are in units of the starting equity, which shrinks over time)
    all_tr = base["trades"]
    overall["traded_value_per_year"] = float(all_tr["value"].sum() / base["equity"].mean() / (len(cal) / 252))
    exit_signals = exit_signal_counts(base["trades"], panel, th, adv, cal)
    exit_signals.to_csv(OUT / "exit_signals.csv", index=False)
    reason_label = lambda r: REASON_LABELS.get(r, r).replace("前幾名", f"前 {args.top_n} 名")
    post_exit = post_exit_returns(base["trades"], prices, cal, group=reason_label)
    post_exit.to_csv(OUT / "post_exit_returns.csv", index=False)

    # ---- 5
    # forward returns are counted in trading days, so they are built on the daily frame first and
    # only then cut down to the Friday screening dates
    w = wide_conditions(panel, th, cal)
    ex_all = forward_excess(w["close"], spy["Close"])
    met_f = {k: v.loc[fridays] for k, v in w["met"].items()}
    ex_f = {h: v.loc[fridays] for h, v in ex_all.items()}
    power, funnel = condition_power(met_f, ex_f)
    power.to_csv(OUT / "condition_power.csv", index=False)
    funnel.to_csv(OUT / "funnel.csv", index=False)
    # the RSI buckets must be taken among the stocks passing the OTHER four conditions (RSI excluded)
    others = np.logical_and.reduce([v.to_numpy(bool) for k, v in met_f.items() if k != "rsi_lt70"])
    rsi_buckets = bucket_table(others, w["rsi"].loc[fridays].to_numpy(float), ex_f[21].to_numpy(float), RSI_BINS)
    rsi_buckets.to_csv(OUT / "rsi_buckets.csv", index=False)
    avg_passing = float(funnel.set_index("condition").loc["all_hard", "avg_passing"])

    # ---- 6
    yr = yearly({"strategy": strat_r, "strategy_gross": gross["equity"].pct_change(), "spy": spy_r, "ew": ew.pct_change()})
    yr.columns = ["策略（計成本）", "策略（不計成本）", "SPY", "成分股等權重"]
    yr.to_csv(OUT / "yearly.csv")

    summary = {"period": [str(cal[0].date()), str(cal[-1].date())], "n_tickers_with_prices": len(prices) - 1,
               "decomposition": dec, "benchmarks": bench.to_dict("records"), "overall_trades": overall,
               "spy_cagr": m["spy_buy_hold"]["cagr"]}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float))

    ctx = {"start": str(cal[0].date()), "end": str(cal[-1].date()), "n_tickers": len(prices) - 1,
           "decomposition": dec, "spy_cagr": m["spy_buy_hold"]["cagr"], "bench": bench, "variants": var,
           "exits": e, "overall": overall, "exit_signals": exit_signals, "power": power, "funnel": funnel,
           "rsi_buckets": rsi_buckets, "yearly": yr, "top_n": args.top_n, "avg_passing": avg_passing,
           "post_exit": post_exit, "expo_before": exposure_before(base, spy)}
    (OUT / "report.md").write_text(build_report(ctx))

    print(f"\n[ablation] results -> {OUT}")
    for k in dec["gap_log"]:
        print(f"  gap {k:16s} {dec['gap_log'][k] * 100:+6.1f}   share of gap {dec['share_of_gap'][k]:.0%}")
    print(f"  gap {'total':16s} {dec['total'] * 100:+6.1f}")
    print(bench.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
