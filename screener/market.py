"""大盤環境（總體經濟）判斷。

客戶文件第一節列出要追蹤的指標，但沒有給出「如何判斷順風／逆風」的規則。
這裡的門檻與加總方式是原型的預設假設，需與客戶確認後再調整。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"

FRED_SERIES = {
    "DGS10": "10 年期美債殖利率",
    "DGS2": "2 年期美債殖利率",
    "DFF": "聯邦基金利率",
    "CPIAUCSL": "消費者物價指數 (CPI)",
    "WALCL": "聯準會資產負債表",
    "RRPONTSYD": "逆回購 (RRP)",
    "INDPRO": "工業生產指數",
}

# 美林時鐘：各景氣階段通常較有利的產業（GICS 產業名稱）
STAGE_SECTORS = {
    "復甦": {"Information Technology", "Consumer Discretionary", "Industrials", "Financials"},
    "過熱": {"Energy", "Materials", "Industrials", "Financials"},
    "停滯性通膨": {"Energy", "Materials", "Utilities", "Consumer Staples"},
    "衰退": {"Utilities", "Health Care", "Consumer Staples"},
}
STAGE_NOTES = {
    "復甦": "經濟成長向上、通膨向下：股市整體有利，科技、非必需消費、工業、金融通常表現較好。",
    "過熱": "經濟成長向上、通膨向上：原物料與能源通常較強，須留意利率上升。",
    "停滯性通膨": "經濟成長向下、通膨向上：股市壓力較大，能源、原物料與防禦型產業相對抗跌。",
    "衰退": "經濟成長向下、通膨向下：防禦型產業（公用事業、醫療、必需消費）通常相對穩定。",
}
VERDICT_POSITION = {"順風": (0.8, 1.0), "中性": (0.5, 0.7), "逆風": (0.2, 0.4)}
VERDICT_ICON = {"順風": "🟢", "中性": "🟡", "逆風": "🔴"}


@dataclass
class MarketView:
    stage: str
    growth_up: bool
    inflation_up: bool
    signals: list[dict] = field(default_factory=list)
    score: int = 0
    verdict: str = "中性"
    as_of: str = ""

    @property
    def favor_sectors(self) -> set[str]:
        return STAGE_SECTORS.get(self.stage, set())

    @property
    def position_range(self) -> tuple[float, float]:
        return VERDICT_POSITION[self.verdict]

    @property
    def stage_note(self) -> str:
        return STAGE_NOTES.get(self.stage, "")


def _months_before(s: pd.Series, months: int) -> float:
    """Value of the last observation at least `months` old."""
    if s.empty:
        return np.nan
    cutoff = s.index[-1] - pd.DateOffset(months=months)
    past = s.loc[:cutoff]
    return float(past.iloc[-1]) if len(past) else np.nan


def _read_fred(series: str, force: bool = False) -> pd.Series:
    folder = CACHE_DIR / "fred"
    folder.mkdir(parents=True, exist_ok=True)
    f = folder / f"{series}.csv"
    fresh = f.exists() and date.fromtimestamp(f.stat().st_mtime) == date.today()
    if force or not fresh:
        resp = requests.get(FRED_URL.format(series=series), timeout=30)
        resp.raise_for_status()
        f.write_text(resp.text)
    df = pd.read_csv(f, parse_dates=["observation_date"]).set_index("observation_date")
    out = pd.to_numeric(df[series], errors="coerce").dropna()
    return out[~out.index.duplicated(keep="last")]


def load_vix(force: bool = False) -> float | None:
    f = CACHE_DIR / "vix.parquet"
    try:
        CACHE_DIR.mkdir(exist_ok=True)
        fresh = f.exists() and date.fromtimestamp(f.stat().st_mtime) == date.today()
        if force or not fresh:
            df = yf.download("^VIX", period="6mo", auto_adjust=True, progress=False, threads=False)
            if df is None or df.empty:
                return None
            close = df["Close"]
            if isinstance(close, pd.DataFrame):
                close = close.iloc[:, 0]
            pd.DataFrame({"Close": close}).to_parquet(f)
        close = pd.read_parquet(f)["Close"]
        if close.dropna().empty:
            return None
        return float(close.dropna().iloc[-1])
    except Exception:
        return None


def load_macro(force: bool = False) -> dict[str, pd.Series]:
    """Fetch the tracked FRED series; a series that fails is simply left out."""
    out = {}
    for series in FRED_SERIES:
        try:
            out[series] = _read_fred(series, force)
        except Exception:
            continue
    return out


def _signal(name: str, value: str, judge: str, direction: int) -> dict:
    arrow = {1: "＋", 0: "±", -1: "－"}[direction]
    return {"指標": name, "目前數值": value, "判斷": judge, "方向": arrow, "分數": direction}


def assess_market(spy: pd.DataFrame, macro: dict[str, pd.Series], vix: float | None = None) -> MarketView:
    """Combine the client's macro indicators into a tailwind / neutral / headwind verdict."""
    signals: list[dict] = []
    growth_up = inflation_up = False
    as_of = ""

    # 1. 大盤趨勢：SPY 相對 200 日均線
    close = spy["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    sma200 = close.rolling(200).mean()
    if sma200.notna().sum() > 25:
        price, ma, ma_prev = float(close.iloc[-1]), float(sma200.iloc[-1]), float(sma200.iloc[-21])
        if price > ma and ma > ma_prev:
            signals.append(_signal("大盤趨勢（SPY 與 200 日均線）", f"{price:.0f} > {ma:.0f}，均線向上", "多頭趨勢", 1))
        elif price < ma:
            signals.append(_signal("大盤趨勢（SPY 與 200 日均線）", f"{price:.0f} < {ma:.0f}", "空頭趨勢", -1))
        else:
            signals.append(_signal("大盤趨勢（SPY 與 200 日均線）", f"{price:.0f} > {ma:.0f}，均線走平", "多頭但轉弱", 0))

    # 2. 利率方向：聯邦基金利率近 3 個月的變化
    dff = macro.get("DFF")
    if dff is not None and not dff.empty:
        now, past = float(dff.iloc[-1]), _months_before(dff, 3)
        as_of = dff.index[-1].date().isoformat()
        change = now - past
        if np.isnan(change):
            signals.append(_signal("利率方向（近 3 個月）", f"{now:.2f}%", "歷史資料不足", 0))
        elif change <= -0.25:
            signals.append(_signal("利率方向（近 3 個月）", f"{now:.2f}%（下降 {abs(change):.2f} 個百分點）", "降息中，有利股市", 1))
        elif change >= 0.25:
            signals.append(_signal("利率方向（近 3 個月）", f"{now:.2f}%（上升 {change:.2f} 個百分點）", "升息中，不利股市", -1))
        else:
            signals.append(_signal("利率方向（近 3 個月）", f"{now:.2f}%（變動 {change:+.2f} 個百分點）", "利率持平", 0))

    # 3. 殖利率曲線：10 年減 2 年
    dgs10, dgs2 = macro.get("DGS10"), macro.get("DGS2")
    if dgs10 is not None and dgs2 is not None and not dgs10.empty and not dgs2.empty:
        spread = float(dgs10.iloc[-1] - dgs2.iloc[-1])
        if spread >= 0.5:
            signals.append(_signal("殖利率曲線（10 年 − 2 年）", f"{spread:+.2f} 個百分點", "正常，經濟擴張", 1))
        elif spread >= 0:
            signals.append(_signal("殖利率曲線（10 年 − 2 年）", f"{spread:+.2f} 個百分點", "曲線趨平", 0))
        else:
            signals.append(_signal("殖利率曲線（10 年 − 2 年）", f"{spread:+.2f} 個百分點", "倒掛，衰退警訊", -1))

    # 4. 通膨：CPI 年增率與其方向
    cpi = macro.get("CPIAUCSL")
    if cpi is not None and len(cpi) > 15:
        base, base_past = _months_before(cpi, 12), _months_before(cpi, 15)
        now_past, yoy = _months_before(cpi, 3), np.nan
        if not np.isnan(base) and base > 0:
            yoy = (float(cpi.iloc[-1]) / base - 1) * 100
        past_yoy = (now_past / base_past - 1) * 100 if not np.isnan(now_past) and not np.isnan(base_past) and base_past > 0 else np.nan
        if not np.isnan(yoy):
            inflation_up = bool(yoy > past_yoy) if not np.isnan(past_yoy) else False
            trend = "上升" if inflation_up else "降溫"
            if yoy < 3:
                signals.append(_signal("通膨（CPI 年增率）", f"{yoy:.1f}%（{trend}）", "溫和，有利股市", 1))
            elif yoy <= 5:
                signals.append(_signal("通膨（CPI 年增率）", f"{yoy:.1f}%（{trend}）", "偏高", 0))
            else:
                signals.append(_signal("通膨（CPI 年增率）", f"{yoy:.1f}%（{trend}）", "過高，不利股市", -1))

    # 5. 流動性：聯準會資產負債表近 3 個月的變化
    walcl = macro.get("WALCL")
    if walcl is not None and not walcl.empty:
        past = _months_before(walcl, 3)
        if not np.isnan(past) and past > 0:
            change = (float(walcl.iloc[-1]) / past - 1) * 100
            if change >= 0.5:
                signals.append(_signal("流動性（資產負債表近 3 個月）", f"{change:+.1f}%", "擴張（QE），有利股市", 1))
            elif change <= -0.5:
                signals.append(_signal("流動性（資產負債表近 3 個月）", f"{change:+.1f}%", "縮表（QT），不利股市", -1))
            else:
                signals.append(_signal("流動性（資產負債表近 3 個月）", f"{change:+.1f}%", "變化不大", 0))

    # 6. 市場波動度
    if vix is not None and not np.isnan(vix):
        if vix < 20:
            signals.append(_signal("市場波動度（VIX）", f"{vix:.1f}", "平穩，有利股市", 1))
        elif vix < 25:
            signals.append(_signal("市場波動度（VIX）", f"{vix:.1f}", "略高", 0))
        else:
            signals.append(_signal("市場波動度（VIX）", f"{vix:.1f}", "恐慌，不利股市", -1))

    # 7. 景氣階段（美林時鐘）：經濟成長方向 x 通膨方向
    ind = macro.get("INDPRO")
    if ind is not None and not ind.empty:
        past = _months_before(ind, 3)
        if not np.isnan(past):
            growth_up = bool(ind.iloc[-1] > past)
    if growth_up and not inflation_up:
        stage = "復甦"
    elif growth_up and inflation_up:
        stage = "過熱"
    elif inflation_up:
        stage = "停滯性通膨"
    else:
        stage = "衰退"

    score = sum(s["分數"] for s in signals)
    if not signals:
        verdict = "中性"
    elif score >= 3:
        verdict = "順風"
    elif score <= -2:
        verdict = "逆風"
    else:
        verdict = "中性"
    return MarketView(stage=stage, growth_up=growth_up, inflation_up=inflation_up, signals=signals,
                      score=score, verdict=verdict, as_of=as_of)
