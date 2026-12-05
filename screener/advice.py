"""買賣建議（依客戶文件的「弱轉強買進、強轉弱賣出」原則）。

客戶文件只定義了訊號，沒有定義綜合判斷規則；這裡的規則是原型的預設假設，需與客戶確認。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .market import MarketView
from .screen import CONDITION_BY_KEY, Condition, Thresholds

STOP_METHODS = ["籌碼峰支撐（VAL／POC）", "EMA60", "2 倍 ATR"]


@dataclass
class AdviceParams:
    buy_score: float = 70.0  # minimum total score for a buy
    rsi_overbought: float = 70.0
    mfi_overbought: float = 80.0
    stop_method: str = STOP_METHODS[0]
    heavy_volume: float = 1.2  # volume / 20-day average volume counted as "帶量"


def _ok(x) -> bool:
    return x is not None and not pd.isna(x)


def _gt(a, b) -> bool:
    return _ok(a) and bool(a > b)


def _lt(a, b) -> bool:
    return _ok(a) and bool(a < b)


def buy_signals(row: pd.Series, t: Thresholds, ap: AdviceParams) -> list[str]:
    """弱轉強訊號（客戶文件 3-1 ~ 3-8）。"""
    heavy = _gt(row.get("vol_ratio"), ap.heavy_volume)
    out = []
    if _gt(row["dif"], 0) and _gt(row["dif"], row["dea"]):
        if _gt(row["dea"], 0) and bool(row.get("macd_gold_5d")):
            out.append("MACD 在 0 軸之上剛形成金叉（近 5 日）")
        elif _gt(row["dea"], 0):
            out.append("MACD 的 DIF 與 DEA 都在 0 軸之上（多頭市場）")
    if bool(row.get("wk_macd_above0")):
        out.append("週線 MACD 在 0 軸之上")
    if _gt(row["close"], row["vwma"]) and heavy:
        out.append("價格帶量站上 VWMA")
    elif _gt(row["close"], row["vwma"]):
        out.append("價格站上 VWMA")
    if _gt(row["vwma"], row["sma"]):
        out.append("VWMA 高於 SMA（上漲放量、下跌縮量）")
    if _gt(row["rsi"], t.rsi_low) and _lt(row["rsi"], ap.rsi_overbought):
        out.append("RSI 在 50 到 70 之間（強勢但未超買）")
    if _gt(row["mfi"], t.mfi_low) and _lt(row["mfi"], ap.mfi_overbought):
        out.append("MFI 在 50 以上（資金淨流入）")
    if _gt(row["aroon_up"], t.aroon_up) and _lt(row["aroon_down"], t.aroon_down):
        out.append("Aroon-Up > 70 且 Aroon-Down < 30（強勁上升趨勢）")
    if bool(row.get("ao_rising")):
        out.append("AO 大於 0 且持續放大（動能增強）")
    if _gt(row["coppock"], 0):
        out.append("Coppock 曲線在 0 以上（長期趨勢向上）")
    if bool(row.get("ema_align")):
        out.append("EMA 多頭排列（收盤 > EMA20 > EMA60 > EMA120）")
    return out


def sell_signals(row: pd.Series, t: Thresholds, ap: AdviceParams) -> list[str]:
    """強轉弱訊號（客戶文件 3-1 ~ 3-8）。"""
    out = []
    if bool(row.get("macd_death_5d")):
        out.append("MACD 剛形成死叉（近 5 日，DIF 下穿 DEA）")
    if _lt(row["dif"], 0) and _lt(row["dea"], 0):
        out.append("MACD 的 DIF 與 DEA 都在 0 軸之下（空頭市場）")
    support = row["vp_poc"] if t.support == "POC" else row["vp_val"]
    if _lt(row["close"], support):
        out.append(f"收盤價跌破籌碼峰支撐（{t.support} {support:.2f}）")
    if _lt(row["close"], row["vwma"]) and _lt(row["vwma"], row["sma"]):
        out.append("價格跌破 VWMA，且 VWMA 低於 SMA（量價背離）")
    elif _lt(row["close"], row["vwma"]) and _gt(row.get("vol_ratio"), ap.heavy_volume):
        out.append("價格帶量跌破 VWMA")
    if _lt(row["rsi"], t.rsi_low):
        out.append("RSI 跌破 50（多頭轉弱）")
    if _lt(row["mfi"], t.mfi_low):
        out.append("MFI 跌破 50（資金淨流出）")
    if _gt(row["aroon_down"], 70) and _lt(row["aroon_up"], 30):
        out.append("Aroon-Down > 70 且 Aroon-Up < 30（強勁下跌趨勢）")
    if _lt(row["close"], row["ema_mid_val"]):
        out.append("收盤價跌破 EMA60（中期趨勢線）")
    return out


def stop_reference(row: pd.Series, t: Thresholds, ap: AdviceParams) -> float:
    if ap.stop_method == STOP_METHODS[1]:
        return float(row["ema_mid_val"])
    if ap.stop_method == STOP_METHODS[2]:
        return float(row["close"] - 2 * row["atr14"])
    return float(row["vp_poc"] if t.support == "POC" else row["vp_val"])


def advise(row: pd.Series, unmet_hard: list[Condition], score_total: float, t: Thresholds, ap: AdviceParams,
           market: MarketView | None) -> dict:
    buys = buy_signals(row, t, ap)
    sells = sell_signals(row, t, ap)
    overbought = _gt(row["rsi"], ap.rsi_overbought) or _gt(row["mfi"], ap.mfi_overbought)
    notes: list[str] = []
    stop = stop_reference(row, t, ap)
    stop_pct = (stop / row["close"] - 1) * 100 if _ok(stop) and row["close"] > 0 else np.nan

    if len(sells) >= 2:
        action, level = "賣出／減碼", "強"
        headline = f"出現 {len(sells)} 個由強轉弱的訊號。"
    elif unmet_hard:
        action, level = "觀望", "—"
        headline = f"有 {len(unmet_hard)} 項必要條件還沒通過，不符合進場條件。"
    elif overbought:
        action, level = "觀望", "—"
        headline = "走勢強勢，但已進入超買區，建議等價格拉回至 VWMA 或籌碼峰支撐附近再進場。"
    elif score_total < ap.buy_score:
        action, level = "觀望", "—"
        headline = f"必要條件全部通過，但總分 {score_total:.0f} 低於買進門檻 {ap.buy_score:.0f}。"
    else:
        action = "買進"
        level = "積極" if score_total >= ap.buy_score + 15 else "一般"
        headline = f"必要條件全部通過、總分 {score_total:.0f}，且沒有明顯的轉弱訊號。"

    if len(sells) == 1:
        notes.append(f"出現 1 個轉弱訊號：{sells[0]}")
    if market is not None:
        low, high = market.position_range
        if market.verdict == "順風":
            notes.append(f"大盤環境順風（{market.stage}），建議總持股約 {low:.0%}–{high:.0%}。")
        elif market.verdict == "中性":
            notes.append(f"大盤環境中性（{market.stage}），建議總持股約 {low:.0%}–{high:.0%}。")
        else:
            notes.append(f"大盤環境逆風（{market.stage}），建議總持股約 {low:.0%}–{high:.0%}，並嚴設停損。")
        if _ok(row.get("sector_favor")):
            notes.append("所屬產業在目前景氣階段屬於順風產業。" if row["sector_favor"] == 1
                         else "所屬產業在目前景氣階段屬於逆風產業，需更嚴格篩選。")
    return {
        "action": action, "level": level, "headline": headline, "buys": buys, "sells": sells, "notes": notes,
        "stop": stop, "stop_pct": stop_pct, "unmet_hard": [c.label for c in unmet_hard],
    }


def advise_all(result: pd.DataFrame, out: dict, t: Thresholds, ap: AdviceParams, market: MarketView | None) -> pd.DataFrame:
    """One advice row per ticker, aligned with `result` (output of run_screen['all'])."""
    hard_keys = out["hard_keys"]
    rows = {}
    for tk, row in result.iterrows():
        unmet = [c for c in out["met"].columns if c in hard_keys and not bool(out["met"].loc[tk, c])]
        unmet_conditions = [CONDITION_BY_KEY[c] for c in unmet]
        a = advise(row, unmet_conditions, float(row["score"]) if _ok(row["score"]) else 0.0, t, ap, market)
        rows[tk] = {
            "advice": a["action"], "advice_level": a["level"], "advice_headline": a["headline"],
            "buy_signals": len(a["buys"]), "sell_signals": len(a["sells"]),
            "advice_notes": " ".join(a["notes"]), "stop_ref": a["stop"], "stop_pct": a["stop_pct"],
            "unmet_hard": "；".join(a["unmet_hard"]),
        }
    return pd.DataFrame(rows).T
