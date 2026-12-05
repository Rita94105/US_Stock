"""Rule engine: every requirement in the client's model is a Condition.

A condition is used in one of three modes:
  hard  - must be met, otherwise the stock is filtered out
  score - contributes to the ranking score of its group
  off   - not used
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd

HARD, SCORE, OFF = "硬性條件", "計分", "不使用"
MODES = [HARD, SCORE, OFF]

GROUPS = ["總體", "趨勢", "量價", "動能", "擺動", "長週期", "籌碼", "財務"]
FUNDAMENTAL_GROUP = "財務"
MACRO_GROUP = "總體"
DEFAULT_WEIGHTS = {"總體": 10, "趨勢": 25, "量價": 20, "動能": 20, "擺動": 15, "長週期": 5, "籌碼": 10, "財務": 15}


@dataclass
class Thresholds:
    rsi_low: float = 50.0
    rsi_high: float = 70.0
    mfi_low: float = 50.0
    mfi_high: float = 70.0
    aroon_up: float = 70.0
    aroon_down: float = 30.0
    support: str = "VAL"  # price must stay above this volume-profile level: VAL or POC
    roe_min: float = 15.0  # percent
    growth_min: float = 15.0  # percent
    growth_max: float | None = None  # percent; the client's document leaves the upper bound blank
    peg_max: float = 0.8
    eps_base: float = 2.0  # minimum trailing EPS so PEG is not distorted by a tiny base
    debt_to_fcf_max: float = 3.0
    debt_to_equity_max: float = 0.5


@dataclass(frozen=True)
class Condition:
    key: str
    label: str
    group: str
    default: str
    fn: Callable[[pd.DataFrame, Thresholds], pd.Series]
    value: Callable[[pd.Series, Thresholds], str] = field(default=lambda r, t: "")

    def met(self, snap: pd.DataFrame, t: Thresholds) -> pd.Series:
        return self.fn(snap, t).fillna(False).astype(bool)


def _f(x: float, digits: int = 2) -> str:
    return "—" if x is None or pd.isna(x) else f"{x:.{digits}f}"


def _pct(x: float) -> str:
    return "—" if x is None or pd.isna(x) else f"{x * 100:.1f}%"


CONDITIONS: list[Condition] = [
    # 總體
    Condition("sector_favor", "所屬產業在目前景氣階段屬於順風產業（美林時鐘）", "總體", SCORE,
              lambda s, t: s["sector_favor"] == 1,
              lambda r, t: "順風" if r.get("sector_favor") == 1 else ("逆風" if r.get("sector_favor") == 0 else "—")),
    # 趨勢
    Condition("macd_trend", "MACD：DIF > 0 且 DIF > DEA（水上金叉）", "趨勢", HARD,
              lambda s, t: (s["dif"] > 0) & (s["dif"] > s["dea"]),
              lambda r, t: f"DIF {_f(r['dif'])} / DEA {_f(r['dea'])}"),
    Condition("macd_above0", "MACD：DIF 與 DEA 都在 0 軸之上（多頭市場）", "趨勢", SCORE,
              lambda s, t: (s["dif"] > 0) & (s["dea"] > 0),
              lambda r, t: f"DIF {_f(r['dif'])} / DEA {_f(r['dea'])}"),
    Condition("wk_macd", "週線 MACD：DIF 與 DEA 都在 0 軸之上", "趨勢", SCORE,
              lambda s, t: s["wk_macd_above0"],
              lambda r, t: "是" if r["wk_macd_above0"] else "否"),
    Condition("ema_align", "EMA 均線多頭排列：收盤 > EMA20 > EMA60 > EMA120", "趨勢", SCORE,
              lambda s, t: s["ema_align"],
              lambda r, t: "是" if r["ema_align"] else "否"),
    # 量價
    Condition("close_gt_vwma", "收盤價 > VWMA（帶量突破平均籌碼成本）", "量價", HARD,
              lambda s, t: s["close"] > s["vwma"],
              lambda r, t: f"收盤 {_f(r['close'])} / VWMA {_f(r['vwma'])}"),
    Condition("vwma_gt_sma", "VWMA > SMA（上漲放量、下跌縮量）", "量價", SCORE,
              lambda s, t: s["vwma"] > s["sma"],
              lambda r, t: f"VWMA {_f(r['vwma'])} / SMA {_f(r['sma'])}"),
    Condition("mfi_gt50", "MFI > 50（資金淨流入）", "量價", HARD,
              lambda s, t: s["mfi"] > t.mfi_low,
              lambda r, t: f"MFI {_f(r['mfi'], 1)}"),
    Condition("mfi_lt70", "MFI < 70（資金尚未過熱）", "量價", SCORE,
              lambda s, t: s["mfi"] < t.mfi_high,
              lambda r, t: f"MFI {_f(r['mfi'], 1)}"),
    # 動能
    Condition("aroon_up", "Aroon-Up > 70（近期持續創新高）", "動能", HARD,
              lambda s, t: s["aroon_up"] > t.aroon_up,
              lambda r, t: f"Aroon-Up {_f(r['aroon_up'], 0)}"),
    Condition("aroon_down", "Aroon-Down < 30（距離創新低很遠）", "動能", SCORE,
              lambda s, t: s["aroon_down"] < t.aroon_down,
              lambda r, t: f"Aroon-Down {_f(r['aroon_down'], 0)}"),
    Condition("ao_rising", "AO > 0 且柱體持續放大（動能增強）", "動能", SCORE,
              lambda s, t: s["ao_rising"],
              lambda r, t: f"AO {_f(r['ao'])}"),
    Condition("rs_outperform", "近 3 個月漲幅勝過 SPY", "動能", SCORE,
              lambda s, t: s["rs_3m"] > 0,
              lambda r, t: f"相對 SPY {_pct(r['rs_3m'])}"),
    # 擺動
    Condition("rsi_gt50", "RSI > 50（多頭佔上風）", "擺動", SCORE,
              lambda s, t: s["rsi"] > t.rsi_low,
              lambda r, t: f"RSI {_f(r['rsi'], 1)}"),
    Condition("rsi_lt70", "RSI < 70（尚未超買）", "擺動", HARD,
              lambda s, t: s["rsi"] < t.rsi_high,
              lambda r, t: f"RSI {_f(r['rsi'], 1)}"),
    Condition("kdj_above50", "KDJ：K 與 D 都在 50 之上", "擺動", SCORE,
              lambda s, t: (s["kdj_k"] > 50) & (s["kdj_d"] > 50),
              lambda r, t: f"K {_f(r['kdj_k'], 1)} / D {_f(r['kdj_d'], 1)}"),
    # 長週期
    Condition("coppock_gt0", "Coppock 曲線 > 0（長期上升趨勢確立）", "長週期", SCORE,
              lambda s, t: s["coppock"] > 0,
              lambda r, t: f"Coppock {_f(r['coppock'], 1)}"),
    # 籌碼
    Condition("above_support", "收盤價未跌破籌碼峰支撐", "籌碼", SCORE,
              lambda s, t: s["close"] > np.where(t.support == "POC", s["vp_poc"], s["vp_val"]),
              lambda r, t: f"收盤 {_f(r['close'])} / {t.support} {_f(r['vp_poc'] if t.support == 'POC' else r['vp_val'])}"),
    # 財務
    Condition("roe_min", "ROE ≥ 門檻（免費資料僅提供近四季，非 5 年平均）", "財務", SCORE,
              lambda s, t: s["roe"] >= t.roe_min / 100,
              lambda r, t: f"ROE {_pct(r['roe'])}"),
    Condition("growth_range", "預估 EPS 成長率介於下限與上限之間", "財務", SCORE,
              lambda s, t: (s["eps_growth"] >= t.growth_min) & ((s["eps_growth"] <= t.growth_max) if t.growth_max is not None else True),
              lambda r, t: f"成長率 {_pct(r['eps_growth'])}"),
    Condition("peg_max", "PEG ≤ 門檻（且 EPS 基期高於下限）", "財務", SCORE,
              lambda s, t: (s["peg"] <= t.peg_max) & (s["eps_growth"] > 0) & (s["trailing_eps"] >= t.eps_base),
              lambda r, t: f"PEG {_f(r['peg'])}"),
    Condition("debt_fcf", "總負債 / 自由現金流 ≤ 門檻", "財務", SCORE,
              lambda s, t: s["debt_to_fcf"] <= t.debt_to_fcf_max,
              lambda r, t: f"{_f(r['debt_to_fcf'], 1)} 年"),
    Condition("debt_equity", "負債權益比 ≤ 門檻", "財務", SCORE,
              lambda s, t: s["debt_to_equity"] <= t.debt_to_equity_max,
              lambda r, t: f"D/E {_f(r['debt_to_equity'])}"),
]

CONDITION_BY_KEY = {c.key: c for c in CONDITIONS}


def fundamentals_available(snap: pd.DataFrame) -> bool:
    return "roe" in snap.columns and snap["roe"].notna().any()


def run_screen(snap: pd.DataFrame, modes: dict[str, str], weights: dict[str, int], t: Thresholds,
               top_n: int = 15) -> dict:
    if snap.empty:
        raise ValueError("沒有可分析的股票資料")
    fund_ok = fundamentals_available(snap)

    effective_modes = dict(modes)
    if not fund_ok:
        for c in CONDITIONS:
            if c.group == FUNDAMENTAL_GROUP:
                effective_modes[c.key] = OFF
    if "sector_favor" not in snap.columns:  # macro data unavailable
        for c in CONDITIONS:
            if c.group == MACRO_GROUP:
                effective_modes[c.key] = OFF

    met = pd.DataFrame({c.key: c.met(snap, t) for c in CONDITIONS if effective_modes[c.key] != OFF}, index=snap.index)
    hard_keys = [c.key for c in CONDITIONS if effective_modes[c.key] == HARD]
    score_keys = [c.key for c in CONDITIONS if effective_modes[c.key] == SCORE]

    result = snap.copy()
    result["hard_met"] = met[hard_keys].sum(axis=1) if hard_keys else 0
    result["hard_total"] = len(hard_keys)
    result["passed"] = (result["hard_met"] == result["hard_total"]) if hard_keys else True

    # group score: every condition inside a group weighs the same, groups are weighted by `weights`
    group_scores = {}
    for g in GROUPS:
        keys = [k for k in score_keys if CONDITION_BY_KEY[k].group == g]
        if keys and weights.get(g, 0) > 0:
            group_scores[g] = (met[keys].mean(axis=1), weights[g])
    if group_scores:
        total_w = sum(w for _, w in group_scores.values())
        result["score"] = sum(s * w for s, w in group_scores.values()) / total_w * 100
    else:
        result["score"] = np.nan
    result["score_met"] = met[score_keys].sum(axis=1) if score_keys else 0
    result["score_total"] = len(score_keys)

    sort_cols = ["score", "rs_3m"]
    result = result.sort_values(["passed"] + sort_cols, ascending=[False, False, False], na_position="last")
    picked = result[result["passed"]].head(top_n).copy()
    picked["rank"] = range(1, len(picked) + 1)
    # stocks that miss exactly one hard condition, offered when the strict list is shorter than top_n
    alternates = result[~result["passed"] & (result["hard_met"] == result["hard_total"] - 1)].head(top_n).copy()

    per_condition = [(c, int(met[c.key].sum())) for c in CONDITIONS if effective_modes[c.key] != OFF]
    funnel = []
    remaining = pd.Series(True, index=snap.index)
    for c in CONDITIONS:
        if effective_modes[c.key] == HARD:
            remaining = remaining & met[c.key]
            funnel.append((c, int(remaining.sum())))
    return {"all": result, "picked": picked, "alternates": alternates, "met": met,
            "hard_keys": hard_keys, "score_keys": score_keys, "effective_modes": effective_modes,
            "per_condition": per_condition, "funnel": funnel, "fundamentals_used": fund_ok}


def checklist(out: dict, ticker: str, t: Thresholds) -> pd.DataFrame:
    """Condition-by-condition status of one stock."""
    row = out["all"].loc[ticker]
    rows = []
    for c in CONDITIONS:
        mode = out["effective_modes"][c.key]
        if mode == OFF:
            continue
        rows.append({
            "類別": c.group,
            "條件": c.label,
            "目前數值": c.value(row, t),
            "模式": mode,
            "達成": "✓" if bool(out["met"].loc[ticker, c.key]) else "✗",
        })
    return pd.DataFrame(rows)
