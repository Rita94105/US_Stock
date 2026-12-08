"""Document-faithful ("strict") entry conditions and sell events.

Entry: every condition in the client's document (section 5-1) must hold at the same time,
using the stricter wording of the document's text (not only its 4-step table), plus the
upgraded entry logic ("price above EMA20/60 and not below the key volume-profile support").

Sell: the document defines strength/weakness *turning points*. These are computed as events
(true only on the day the turn happens), never as persistent states, and every signal the
document lists is implemented.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from typing import Callable

from .screen import CONDITIONS, DEFAULT_WEIGHTS, SCORE, Thresholds, run_screen

DIVERGENCE_WINDOW = 60   # trading days compared for a "price new high, indicator does not" divergence
HEAVY_VOLUME = 1.2       # volume / 20-day average volume counted as "帶量"


# --------------------------------------------------------------------------- entry
def strict_conditions(snap: pd.DataFrame, t: Thresholds) -> pd.DataFrame:
    """One boolean column per strict entry condition, aligned with `snap`."""
    support = snap["vp_poc"] if t.support == "POC" else snap["vp_val"]
    return pd.DataFrame({
        "macd_above_zero_golden": (snap["dif"] > 0) & (snap["dea"] > 0) & (snap["dif"] > snap["dea"]),
        "price_above_vwma_vwma_above_sma": (snap["close"] > snap["vwma"]) & (snap["vwma"] > snap["sma"]),
        "aroon_up_gt70_down_lt30": (snap["aroon_up"] > 70) & (snap["aroon_down"] < 30),
        "ao_positive_rising": snap["ao_rising"] == True,  # noqa: E712
        "rsi_mfi_between_50_70": (snap["rsi"] > 50) & (snap["rsi"] < 70) & (snap["mfi"] > 50) & (snap["mfi"] < 70),
        "above_ema20_60_and_support": (snap["close"] > snap["ema_short_val"]) & (snap["close"] > snap["ema_mid_val"])
                                       & (snap["close"] > support),
    }, index=snap.index)


STRICT_LABELS = {
    "macd_above_zero_golden": "MACD：DIF 與 DEA 都在 0 之上，且 DIF > DEA（水上金叉）",
    "price_above_vwma_vwma_above_sma": "收盤價 > VWMA，且 VWMA > 20 日 SMA（帶量突破平均成本）",
    "aroon_up_gt70_down_lt30": "Aroon-Up > 70 且 Aroon-Down < 30（近期持續創新高）",
    "ao_positive_rising": "AO > 0 且柱體持續放大",
    "rsi_mfi_between_50_70": "50 < RSI < 70 且 50 < MFI < 70（強勢但未超買）",
    "above_ema20_60_and_support": "收盤價站在 EMA20 與 EMA60 之上，且未跌破籌碼峰支撐",
}


def strict_passed(snap: pd.DataFrame, t: Thresholds) -> pd.Series:
    return strict_conditions(snap, t).all(axis=1)


def strict_passed_except(exclude=()) -> Callable:
    """`strict_passed` with the listed entry conditions ignored. For ablation diagnostics only
    (what does one condition add on top of the other five); it is not a rule variant to adopt."""
    exclude = set(exclude)

    def fn(snap: pd.DataFrame, t: Thresholds) -> pd.Series:
        met = strict_conditions(snap, t)
        return met[[k for k in met.columns if k not in exclude]].all(axis=1)
    return fn


def rank_scores(snap: pd.DataFrame, t: Thresholds, weights: dict | None = None) -> pd.Series:
    """Ranking score among the stocks that pass: the prototype's scoring model (every condition
    in scoring mode, no hard filter), highest first."""
    modes = {c.key: SCORE for c in CONDITIONS}
    return run_screen(snap, modes, weights or dict(DEFAULT_WEIGHTS), t)["all"]["score"]


# --------------------------------------------------------------------------- full strict screen (app + report)
class StrictCondition:
    """Label carrier with the attributes the app reads from the prototype's Condition."""
    def __init__(self, key: str, label: str, group: str):
        self.key, self.label, self.group = key, label, group


FUND_LABELS = {
    "roe_min": "5 年平均 ROE ≥ 15%（SEC 年報，至少 3 個年度）",
    "roic_min": "ROIC ≥ 12%（稅後營業利益 ÷（總資產 − 現金））",
    "debt_fcf_max": "總債務 / 自由現金流 ≤ 3 年",
    "de_max": "負債權益比 (D/E) ≤ 0.5",
    "ocf_ni_min": "營業現金流 / 淨利 ≥ 1.0",
    "growth_min": "預估每股盈餘成長率 ≥ 15%（代替文件要求的預估淨利增速）",
    "peg_max": "PEG ≤ 0.8",
}
STRICT_CONDS = [StrictCondition(k, STRICT_LABELS[k], "技術面（必要）") for k in STRICT_LABELS] + \
               [StrictCondition(k, FUND_LABELS[k], "財務（必要）") for k in FUND_LABELS]
FUND_VALUE_COLS = {"roe_min": "roe", "roic_min": "roic", "debt_fcf_max": "debt_fcf", "de_max": "de",
                   "ocf_ni_min": "ocf_ni"}


def _value_text(key: str, r: pd.Series, t: Thresholds) -> str:
    f = lambda x, d=2: "—" if x is None or pd.isna(x) else f"{x:.{d}f}"  # noqa: E731
    pct = lambda x: "—" if x is None or pd.isna(x) else f"{x:.1%}"  # noqa: E731
    support = r["vp_poc"] if t.support == "POC" else r["vp_val"]
    return {
        "macd_above_zero_golden": f"DIF {f(r['dif'])} / DEA {f(r['dea'])}",
        "price_above_vwma_vwma_above_sma": f"收盤 {f(r['close'])} / VWMA {f(r['vwma'])} / SMA {f(r['sma'])}",
        "aroon_up_gt70_down_lt30": f"Aroon-Up {f(r['aroon_up'], 0)} / Aroon-Down {f(r['aroon_down'], 0)}",
        "ao_positive_rising": f"AO {f(r['ao'])}",
        "rsi_mfi_between_50_70": f"RSI {f(r['rsi'], 1)} / MFI {f(r['mfi'], 1)}",
        "above_ema20_60_and_support": f"收盤 {f(r['close'])} / {t.support} {f(support)}",
        "roe_min": f"{pct(r.get('sec_roe'))}（5 年平均）",
        "roic_min": pct(r.get("sec_roic")),
        "debt_fcf_max": f"{f(r.get('sec_debt_fcf'), 1)} 年",
        "de_max": f(r.get("sec_de")),
        "ocf_ni_min": f(r.get("sec_ocf_ni")),
        "growth_min": pct(r.get("eps_growth") / 100 if pd.notna(r.get("eps_growth")) else np.nan),
        "peg_max": f(r.get("peg")),
    }[key]


def run_strict_screen(snap: pd.DataFrame, t: Thresholds, fund: pd.DataFrame | None, weights: dict | None = None,
                      top_n: int = 15) -> dict:
    """Strict screen with the same result shape as screen.run_screen, so the app can display either.

    `fund`: per-ticker point-in-time SEC metrics + the five threshold flags (index = ticker), or
    None when the SEC data has not been built (the five SEC thresholds then count as not met).
    The two estimate-based thresholds (growth, PEG) always use the snapshot's current estimates.
    """
    tech = strict_conditions(snap, t)
    fund = fund.reindex(snap.index) if fund is not None else None

    def flag(col):
        return fund[col].fillna(False).astype(bool) if fund is not None else pd.Series(False, index=snap.index)

    growth_ok = (snap["eps_growth"] >= t.growth_min).fillna(False) if "eps_growth" in snap else pd.Series(False, index=snap.index)
    peg_ok = (snap["peg"] <= t.peg_max).fillna(False) if "peg" in snap else pd.Series(False, index=snap.index)
    met = pd.concat([tech, pd.DataFrame({"roe_min": flag("roe_min"), "roic_min": flag("roic_min"),
                                         "debt_fcf_max": flag("debt_fcf_max"), "de_max": flag("de_max"),
                                         "ocf_ni_min": flag("ocf_ni_min"), "growth_min": growth_ok,
                                         "peg_max": peg_ok})], axis=1)
    result = snap.copy()
    if fund is not None:
        for k, col in FUND_VALUE_COLS.items():
            result[f"sec_{col}"] = fund[col].reindex(result.index)
    keys = [c.key for c in STRICT_CONDS]
    result["hard_met"] = met[keys].sum(axis=1)
    result["hard_total"] = len(keys)
    result["passed"] = met[keys].all(axis=1)
    score = rank_scores(snap, t, weights) if len(snap) else pd.Series(dtype=float)
    result["score"] = score.reindex(result.index)
    result["score_met"] = met[keys].sum(axis=1)
    result["score_total"] = len(keys)
    result = result.sort_values(["passed", "score", "rs_3m"], ascending=[False, False, False], na_position="last")
    picked = result[result["passed"]].head(top_n).copy()
    picked["rank"] = range(1, len(picked) + 1)
    tech_only = tech.all(axis=1) & ~result["passed"]          # every technical condition holds, a financial one does not
    alternates = result[tech_only].head(top_n).copy()
    per_condition = [(c, int(met[c.key].sum())) for c in STRICT_CONDS]
    remaining, funnel = pd.Series(True, index=snap.index), []
    for c in STRICT_CONDS:
        remaining = remaining & met[c.key]
        funnel.append((c, int(remaining.sum())))
    return {"all": result, "picked": picked, "alternates": alternates, "met": met, "hard_keys": keys,
            "score_keys": [], "effective_modes": {k: "硬性條件" for k in keys},
            "per_condition": per_condition, "funnel": funnel, "fundamentals_used": fund is not None,
            "tech_met": tech}


def strict_checklist(out: dict, ticker: str, t: Thresholds) -> pd.DataFrame:
    """Condition-by-condition status of one stock under the strict rules."""
    row = out["all"].loc[ticker]
    rows = []
    for c in STRICT_CONDS:
        ok = bool(out["met"].loc[ticker, c.key])
        value = _value_text(c.key, row, t)
        if c.key in FUND_LABELS and c.key not in ("growth_min", "peg_max") and not out["fundamentals_used"]:
            ok = None
        rows.append({"類別": c.group, "條件": c.label, "目前數值": value, "達成": "—" if ok is None else ("✓" if ok else "✗")})
    return pd.DataFrame(rows)


def strict_advise_all(result: pd.DataFrame, out: dict, events: pd.Series, t: Thresholds) -> pd.DataFrame:
    """One advice row per ticker under the strict rules. `events`: ticker -> list of the sell
    events that occurred on the latest day. There is no stop-loss in the strict rules; the
    volume-profile support is shown as a reference level only."""
    rows = {}
    labels = {c.key: c.label for c in STRICT_CONDS}
    for tk, row in result.iterrows():
        unmet = [labels[k] for k in out["hard_keys"] if not bool(out["met"].loc[tk, k])]
        fired = list(events.get(tk, []))
        if unmet:
            action, level = "觀望", "—"
            headline = f"有 {len(unmet)} 項必要條件還沒通過，不符合文件的進場條件。"
        else:
            action, level = "買進", "—"
            headline = "符合文件規定的全部進場條件。"
        notes = []
        if fired:
            notes.append("最新交易日出現賣出訊號：" + "、".join(fired) + "。" + ("已持有者應在下一個交易日開盤賣出。" if level != "—" else ""))
        if not out["fundamentals_used"]:
            notes.append("SEC 歷史財報尚未建立，5 項財務門檻暫時無法判斷。")
        support = row["vp_poc"] if t.support == "POC" else row["vp_val"]
        rows[tk] = {"advice": action, "advice_level": level, "advice_headline": headline,
                    "buy_signals": len(out["hard_keys"]) - len(unmet), "sell_signals": len(fired),
                    "advice_notes": " ".join(notes), "stop_ref": support,
                    "stop_pct": (support / row["close"] - 1) * 100 if pd.notna(support) and row["close"] > 0 else np.nan,
                    "unmet_hard": "；".join(unmet), "fired_events": "、".join(fired)}
    return pd.DataFrame(rows).T


def latest_sell_events(prices: dict, p, t: Thresholds) -> pd.Series:
    """ticker -> sell events (labels) that occurred on the most recent trading day."""
    from .indicators import compute_daily_indicators, volume_profile
    out = {}
    for tk, df in prices.items():
        if len(df) < p.min_bars:
            continue
        ev = compute_sell_events(compute_daily_indicators(df, p))
        last = ev.iloc[-1]
        fired = [SELL_LABELS[c] for c in ev.columns if bool(last[c])]
        support_key = "poc" if t.support == "POC" else "val"
        now, before = volume_profile(df, p.vp_lookback, p.vp_bins), volume_profile(df.iloc[:-1], p.vp_lookback, p.vp_bins)
        if len(df) > 1 and df["Close"].iloc[-2] >= before[support_key] and df["Close"].iloc[-1] < now[support_key]:
            fired.append(SELL_LABELS["support_break"])
        out[tk] = fired
    return pd.Series(out, dtype=object)


# --------------------------------------------------------------------------- sell events
def _cross_below(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a.shift(1) >= b.shift(1)) & (a < b)


def _top_divergence(price: np.ndarray, indicator: pd.Series, window: int) -> np.ndarray:
    """True on days when the close exceeds every close of the previous `window` days while the
    indicator is below its value on the day of that previous high."""
    n = len(price)
    out = np.zeros(n, dtype=bool)
    if n <= window:
        return out
    ind = indicator.to_numpy(float)
    prior = sliding_window_view(price[:-1], window)            # prior[t-window] ends at t-1
    ind_win = sliding_window_view(ind[:-1], window)
    high_i = np.argmax(prior, axis=1)                           # position of the previous high
    ind_at_high = np.take_along_axis(ind_win, high_i[:, None], axis=1)[:, 0]
    with np.errstate(invalid="ignore"):
        out[window:] = (price[window:] > prior.max(axis=1)) & (ind[window:] < ind_at_high) \
            & ~np.isnan(ind[window:]) & ~np.isnan(ind_at_high)
    return out


def compute_sell_events(ind: pd.DataFrame, divergence_window: int = DIVERGENCE_WINDOW,
                        heavy_volume: float = HEAVY_VOLUME) -> pd.DataFrame:
    """Sell events of the document (3-1 ~ 3-8), each True only on the day it happens.
    `ind` = daily indicators of one ticker (screener.indicators.compute_daily_indicators)."""
    close, rsi, mfi = ind["close"], ind["rsi"], ind["mfi"]
    k, d = ind["kdj_k"], ind["kdj_d"]
    ao, cop, dif, dea = ind["ao"], ind["coppock"], ind["dif"], ind["dea"]
    vol = ind["vol_ratio"]
    turn_down = lambda s: (s > 0) & (s < s.shift(1)) & (s.shift(1) >= s.shift(2))  # noqa: E731
    return pd.DataFrame({
        "rsi_breaks_below_50": (rsi.shift(1) >= 50) & (rsi < 50),
        "rsi_top_divergence": _top_divergence(close.to_numpy(), rsi, divergence_window),
        "kdj_death_cross_above_80": _cross_below(k, d) & (k.shift(1) > 80),
        "mfi_breaks_below_50": (mfi.shift(1) >= 50) & (mfi < 50),
        "mfi_top_divergence": _top_divergence(close.to_numpy(), mfi, divergence_window),
        "price_breaks_vwma_on_volume": _cross_below(close, ind["vwma"]) & (vol > heavy_volume),
        "vwma_crosses_below_sma": _cross_below(ind["vwma"], ind["sma"]),
        "macd_death_cross": _cross_below(dif, dea),
        "macd_breaks_below_zero": (dif.shift(1) >= 0) & (dif < 0),
        "ao_breaks_below_zero": (ao.shift(1) >= 0) & (ao < 0),
        "ao_turns_down_above_zero": turn_down(ao),
        "coppock_turns_down_above_zero": turn_down(cop),
        "aroon_down_crosses_above_up": _cross_below(ind["aroon_up"], ind["aroon_down"]),
    }, index=ind.index).fillna(False).astype(bool)


def support_break_events(panel: pd.DataFrame, t: Thresholds) -> pd.Series:
    """Close crosses below the key volume-profile support (the inverse of the entry condition
    'not below the support'). `panel` is the (date, ticker) snapshot panel."""
    support = "vp_poc" if t.support == "POC" else "vp_val"
    prev_close = panel.groupby(level="ticker")["close"].shift(1)
    prev_support = panel.groupby(level="ticker")[support].shift(1)
    return (prev_close >= prev_support) & (panel["close"] < panel[support])


SELL_LABELS = {
    "rsi_breaks_below_50": "RSI 從上往下跌破 50",
    "rsi_top_divergence": "價格創新高但 RSI 沒有創新高（頂背離）",
    "kdj_death_cross_above_80": "KDJ 在 80 以上出現死亡交叉",
    "mfi_breaks_below_50": "MFI 跌破 50",
    "mfi_top_divergence": "價格創新高但 MFI 沒有創新高（頂背離）",
    "price_breaks_vwma_on_volume": "價格帶量跌破 VWMA",
    "vwma_crosses_below_sma": "VWMA 向下跌破 SMA",
    "macd_death_cross": "MACD 出現死亡交叉",
    "macd_breaks_below_zero": "MACD 的 DIF 跌破 0 軸",
    "ao_breaks_below_zero": "AO 從 0 軸上方跌破 0 軸",
    "ao_turns_down_above_zero": "AO 柱體在 0 軸上方由放大轉為縮短",
    "coppock_turns_down_above_zero": "Coppock 曲線在 0 軸上方向下彎",
    "aroon_down_crosses_above_up": "Aroon-Down 向上穿越 Aroon-Up",
    "support_break": "收盤價跌破籌碼峰支撐",
}
