"""S&P 500 screener prototype built from the client's analysis model (2026-11-04 version).

Run from the project folder:  streamlit run app.py
"""
import html
import re
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st

from screener.advice import STOP_METHODS, AdviceParams, advise, advise_all
from screener.charts import EXTRA_INDICATORS, MIN_INDICATOR_BARS, TIMEFRAMES, stock_chart
from screener.data import BENCHMARK, fundamentals_status, load_bars, load_fundamentals, load_prices, load_statements, load_universe
from screener.finance import format_yearly, fund_checklist
from screener.indicators import IndicatorParams, build_snapshot
from screener.market import STAGE_SECTORS, VERDICT_ICON, assess_market, load_macro, load_vix
from screener.screen import (CONDITIONS, DEFAULT_WEIGHTS, FUNDAMENTAL_GROUP, GROUPS, HARD, MACRO_GROUP, MODES, OFF,
                             SCORE, Thresholds, checklist, run_screen)

HELP_TECH = [
    {"指標": "MACD（平滑異同移動平均線）",
     "白話說明": "兩條不同速度的均線之差（DIF）再取平均（DEA），用來判斷趨勢方向與動能。",
     "客戶的訊號": "DIF 與 DEA 在 0 軸之上＝多頭市場；DIF 上穿 DEA 為金叉（轉強），下穿為死叉（轉弱）。"},
    {"指標": "RSI（相對強弱指數）",
     "白話說明": "最近漲跌力道的比例，範圍 0–100。",
     "客戶的訊號": "50 是多空分界；高於 70 超買、低於 30 超賣；價格創新高但 RSI 沒有創新高稱為背離，是轉弱訊號。"},
    {"指標": "KDJ（隨機指標）",
     "白話說明": "收盤價在近期高低點區間中的位置，K 線靈敏、D 線平緩。",
     "客戶的訊號": "低檔（20 以下）K 上穿 D 為金叉買點；高檔（80 以上）K 下穿 D 為死叉賣點；J 值大於 100 或小於 0 代表短期極端。"},
    {"指標": "MFI（資金流量指數）",
     "白話說明": "類似 RSI，但把成交量也算進去，反映資金是流入還是流出。",
     "客戶的訊號": "突破 50 代表資金淨流入；高於 80 代表資金過熱；價格創新高而 MFI 沒跟上，是高檔轉弱訊號。"},
    {"指標": "VWMA（成交量加權移動平均線）",
     "白話說明": "把成交量大的日子權重算得比較重的均線，可視為市場的平均持有成本。",
     "客戶的訊號": "價格帶量站上 VWMA 為轉強、帶量跌破為轉弱；VWMA 高於一般均線，代表上漲時放量、下跌時量縮，是多頭表現。"},
    {"指標": "AO（動能振盪指標）",
     "白話說明": "短週期均線減去長週期均線（5 與 34），衡量短期動能是否強於中期。",
     "客戶的訊號": "由負轉正代表動能轉強；柱體在零軸上方開始縮短，代表多頭動能減弱。"},
    {"指標": "Coppock Curve（估波曲線）",
     "白話說明": "把兩段漲跌幅加起來再做平滑，原本設計用來抓長期市場底部。",
     "客戶的訊號": "在 0 以下止跌回升是長線買點；向上突破 0 代表長期上升趨勢確立；高檔向下彎代表動能衰竭。"},
    {"指標": "Aroon（阿隆指標）",
     "白話說明": "計算最近一次創新高、創新低距離現在多久，數字越大代表越近。",
     "客戶的訊號": "Aroon-Up 大於 70 且 Aroon-Down 小於 30 代表強勁上升趨勢；兩線交叉代表趨勢改變。"},
    {"指標": "EMA（指數移動平均線）",
     "白話說明": "對最近價格給予較大權重的均線，20／60／120 日分別代表短、中、長期趨勢。",
     "客戶的訊號": "價格站在 EMA20 與 EMA60 之上，並沒有跌破籌碼峰支撐時才進場。"},
    {"指標": "VPVR（可視範圍成交量分布）",
     "白話說明": "把一段時間的成交量依價位分佈，找出交易最集中的價格區域。",
     "客戶的訊號": "POC 是成交量最大的價位；VAL 與 VAH 是七成成交量所在的區間下緣與上緣，VAL 可視為支撐。"},
]

HELP_FIN = [
    {"名詞": "ROE（股東權益報酬率）", "白話說明": "公司用股東的錢賺錢的效率，15% 以上通常被視為優良。"},
    {"名詞": "ROIC（投入資本報酬率）", "白話說明": "公司運用全部投入資本（含借款）的獲利效率。"},
    {"名詞": "PEG", "白話說明": "本益比除以獲利成長率，小於 1 常被視為合理偏低；獲利基期很低時會失真。"},
    {"名詞": "自由現金流（FCF）", "白話說明": "營運賺到的現金扣除設備投資後，真正可以自由運用的錢。"},
    {"名詞": "負債權益比（D/E）", "白話說明": "借款相對股東權益的比例，越高代表槓桿越大。"},
    {"名詞": "總負債／自由現金流", "白話說明": "需要幾年的自由現金流才能還清所有負債。"},
    {"名詞": "營業現金流／淨利", "白話說明": "帳面獲利中真正收到現金的比例，大於 1 代表獲利品質良好。"},
    {"名詞": "利息保障倍數", "白話說明": "獲利是利息支出的幾倍，倍數越高越有能力付息。"},
    {"名詞": "美林時鐘", "白話說明": "依據經濟成長與通膨把景氣分成復甦、過熱、停滯性通膨、衰退四階段，各階段表現較好的產業不同。"},
]

# 需與客戶確認的規格問題；「建議回答」是原型的建議，不是客戶的決定
QUESTIONS = [
    ("所有條件必須同時成立，還是可有優先順序？",
     "實測全部條件同時成立時，S&P 500 只剩 0 檔，選不出 10–15 檔。",
     "少數必要條件用來過濾，其餘條件用來計分排名（原型目前的做法）。"),
    ("財務面和技術面哪個優先？各占多少比重？",
     "財務門檻偏向便宜的價值股，技術條件偏向已經上漲的強勢股，兩者同時要求會互相抵銷。",
     "技術面約 70%，用來決定進場時機；財務面約 30%，用來排除體質差的公司。偏長線投資可改為各半。"),
    ("賣出規則是什麼？",
     "文件只有進場條件，沒有出場與停損，系統無法給出完整的操作建議。",
     "出現 2 個以上轉弱訊號就賣出；停損以跌破 EMA60 或 2 倍 ATR 為準。"),
    ("每檔股票占總資金多少比例？總共持有幾檔？多久重新篩選一次？",
     "沒有資金配置規則，就無法評估風險與報酬。",
     "持有 10–15 檔、每檔約 7–10%；每週重新篩選，每天監控轉弱訊號。"),
    ("每個指標的參數是多少？",
     "文件只說「通常基於日 K 線」，沒有指定參數，而不同參數的結果差異很大。",
     "先用業界慣用參數（RSI 14、MACD 12/26/9、Aroon 25、VWMA 20、AO 5/34），之後用回測調整。"),
    ("趨勢指標要看日線還是週線？",
     "文件寫「周／日線級別」，但沒有說明哪一個指標用哪一種。",
     "週線判斷大趨勢，日線決定進場時機。"),
    ("「預計淨利增速」怎麼定義？上限是多少？",
     "文件只寫到「15%≤G≤」，上限被截斷；資料源多數只提供預估 EPS（每股盈餘），不一定有淨利。",
     "用分析師預估的下一年度 EPS 成長率，範圍 15%–50%；過高的預估通常不可靠。"),
    ("PEG 要怎麼計算？",
     "不同算法的 PEG 差很多，而且獲利基期很低時會失真。",
     "預估本益比除以預估成長率，並排除 EPS 低於 2 美元的公司。"),
    ("淨值為負的公司（例如大量買回庫藏股的 Apple）要怎麼計算 ROE？",
     "淨值為負時 ROE 沒有意義。",
     "這類公司改用 ROIC 判斷。"),
    ("負債權益比 ≤ 0.5 是否要按產業調整？",
     "金融業、公用事業、REITs 本來就是高槓桿；實測公用事業 0%、REITs 10% 能通過，能源業則有 62%。",
     "按產業設定不同門檻，或金融業與 REITs 不適用這一條。"),
    ("總體經濟指標會如何改變選股結果？",
     "文件只列出要追蹤的指標，沒有寫對應的規則，例如升息時要調整什麼。",
     "順風時正常選股；中性時持股五到七成；逆風時只保留分數最高的股票並降低持股。"),
    ("護城河、市場規模、市占率的資料從哪裡取得？",
     "這些是定性資料，沒有免費的結構化來源。",
     "先由人工在系統內評分（1–5 分），之後再評估用 AI 從年報整理。"),
    ("VPVR 的「可視範圍」要取多長時間？支撐看 POC 還是 VAL？",
     "可視範圍會隨圖表縮放而改變，系統需要固定的天數才有一致的標準。",
     "固定取 252 個交易日，支撐看 VAL。"),
    ("Coppock 曲線要用日線還是原始設計的月線？",
     "它原本是抓長期底部的月線指標，套用在個股日線會有很多假訊號。",
     "使用週線或月線，用來確認大趨勢，不用於短線進出。"),
    ("驗收標準是什麼？",
     "沒有標準就無法判斷系統是否有效，也無法決定參數怎麼調整。",
     "以 3–5 年回測，報酬優於 SPY、最大下跌幅度小於 SPY，且換手率在可接受範圍內。"),
    ("可接受的資料費用預算是多少？需要多即時的資料？",
     "免費資料（Yahoo）不保證穩定且有延遲；付費資料源每月數十到數百美元。",
     "原型階段用免費資料；正式上線時，若只需要收盤後的數據，每月數十美元的資料源就足夠。"),
]

NOTES = """
- **預設的硬性條件**是客戶文件中 4 步驟選股表（MACD 趨勢、價格高於 VWMA 且 MFI 大於 50、Aroon-Up 大於 70、RSI 小於 70）；其餘條件預設為計分。
- 文件的文字敘述要求所有條件同時成立，但這樣通常選不出 10–15 檔，所以原型改用「硬性條件過濾＋計分排名」。
- **大盤環境的判斷規則是原型預設**：客戶文件只列出要追蹤的總體指標，沒有給出判斷規則；順風／中性／逆風的門檻、建議持股比例與各階段的順風產業都需要客戶確認。
- **買賣建議的規則也是原型預設**：買進須通過全部硬性條件、總分達到門檻、未超買且轉弱訊號少於 2 個；出現 2 個以上轉弱訊號則建議賣出／減碼。客戶文件尚未定義賣出與停損規則。
- 財務數據為近似值：5 年平均 ROE、ROIC、營業現金流／淨利等來自 Yahoo 的年度財報；預估成長率與 PEG 以 Yahoo 的預估 EPS 計算，並非客戶所說的「預估淨利增速」。
- VPVR 以固定回看天數計算（預設 252 個交易日），因為「可視範圍」會隨圖表縮放而改變。Coppock 曲線以日線計算，原始設計是月線。
- 股票池為目前的 S&P 500 成分股，回測時需改用歷史成分股，避免高估績效。
- 原型沒有回測、部位管理與護城河等定性分析。
"""

FUND_COLS = ["roe", "return_on_capital", "eps_growth", "peg", "trailing_eps", "debt_to_fcf", "debt_to_equity", "forward_pe",
             "trailing_pe", "gross_margin", "operating_margin", "profit_margin", "revenue_growth", "price_to_book", "ev_to_ebitda"]
VALUE_COLS = {
    "close": ("收盤價", 2), "rsi": ("RSI", 1), "mfi": ("MFI", 1), "aroon_up": ("Aroon-Up", 0), "aroon_down": ("Aroon-Down", 0),
    "dif": ("MACD DIF", 2), "dea": ("MACD DEA", 2), "ao": ("AO", 2), "coppock": ("Coppock", 1),
    "ret_3m": ("3 個月報酬", "percent"), "rs_3m": ("3 個月相對 SPY", "percent"),
    "roe": ("ROE", "percent"), "eps_growth": ("預估 EPS 成長率", "percent"), "peg": ("PEG", 2),
    "debt_to_fcf": ("總負債／自由現金流", 1), "debt_to_equity": ("負債權益比", 2), "forward_pe": ("預估本益比", 1),
}
ADVICE_ICON = {"買進": "🟢", "觀望": "🟡", "賣出／減碼": "🔴"}


def fmt(col: str, fmt_type, v) -> str:
    if v is None or pd.isna(v):
        return "—"
    return f"{v * 100:.1f}%" if fmt_type == "percent" else f"{round(v, fmt_type):,}"


def display_frame(frame: pd.DataFrame, advice: pd.DataFrame | None) -> pd.DataFrame:
    d = pd.DataFrame(index=frame.index)
    if "rank" in frame:
        d["排名"] = frame["rank"]
    d["代碼"] = frame.index
    d["公司"] = frame["name"]
    sector = frame["sector"].fillna("")
    if "sector_favor" in frame:
        tilt = frame["sector_favor"].map(lambda v: "" if pd.isna(v) else ("（順風）" if v == 1 else "（逆風）"))
        d["產業"] = sector + tilt
    else:
        d["產業"] = sector
    if advice is not None:
        a = advice.loc[frame.index]
        d["建議"] = a["advice"] + a["advice_level"].map(lambda v: f"（{v}）" if v != "—" else "")
        d["轉弱訊號"] = a["sell_signals"].astype(int).astype(str)
        d["停損參考"] = [fmt("x", 2, v) for v in a["stop_ref"]]
    d["總分"] = frame["score"].map(lambda v: "—" if pd.isna(v) else int(round(v)))
    d["硬性條件"] = frame["hard_met"].astype(str) + "/" + frame["hard_total"].astype(str)
    d["計分條件"] = frame["score_met"].astype(str) + "/" + frame["score_total"].astype(str)
    for col, (label, fmt_type) in VALUE_COLS.items():
        if col in frame:
            d[label] = [fmt(col, fmt_type, v) for v in frame[col]]
    return d.reset_index(drop=True)


def show_advice(tk: str) -> dict:
    """Advice card for one ticker; returns the advice dict for the caller."""
    row = out["all"].loc[tk]
    hard_keys = out["hard_keys"]
    unmet = [c for c in CONDITIONS if c.key in hard_keys and not bool(out["met"].loc[tk, c.key])]
    score = float(row["score"]) if pd.notna(row["score"]) else 0.0
    a = advise(row, unmet, score, t, ap, view)
    icon = ADVICE_ICON.get(a["action"], "")
    level = f"（{a['level']}）" if a["level"] != "—" else ""
    st.markdown(f"### {icon} 建議：{a['action']}{level}")
    c1, c2 = st.columns([3, 2])
    with c1:
        st.write(a["headline"])
        if a["notes"]:
            st.markdown("**其他提醒**")
            for s in a["notes"]:
                st.markdown(f"- {s}")
    with c2:
        support = row["vp_poc"] if t.support == "POC" else row["vp_val"]
        values = [row["close"], support, row["vwma"], row["ema_short_val"], row["ema_mid_val"], a["stop"]]
        levels = pd.DataFrame({
            "參考價位": ["現價", f"籌碼峰支撐（{t.support}）", "VWMA", f"EMA{p.ema_short}", f"EMA{p.ema_mid}", f"停損參考（{ap.stop_method}）"],
            "價格": [f"{v:,.2f}" if pd.notna(v) else "—" for v in values],
            "距現價": [f"{(v / row['close'] - 1) * 100:+.1f}%" if pd.notna(v) else "—" for v in values],
        })
        st.table(levels)
    return a


st.set_page_config(page_title="美股強勢股篩選器", page_icon="📈", layout="wide")
st.title("美股強勢股篩選器（原型）")
st.caption("依據客戶「分析模型 20261104」建立：大盤環境 → 財務體質 → 技術面 → 選股與買賣建議。資料來源為 Yahoo Finance 與 FRED，僅供原型驗證。")

# ============================================================================ sidebar: data
refresh = False
with st.sidebar:
    st.header("1. 資料")
    try:
        universe = load_universe()
    except Exception as exc:
        st.error(f"無法取得 S&P 500 成分股清單：{exc}")
        st.stop()
    tickers = universe["ticker"].tolist()
    with st.spinner("載入價格資料…"):
        try:
            prices = load_prices(tickers, progress=st.progress(0.0, text="準備下載…"))
        except Exception as exc:
            st.error(str(exc))
            st.stop()
    if st.button("重新下載價格與總體數據"):
        refresh = True
        prices = load_prices(tickers, force=True, progress=st.progress(0.0, text="準備下載…"))
    st.caption(f"股票池：S&P 500 共 {len(tickers)} 檔，已取得 {len(prices) - 1} 檔價格。")

    status = fundamentals_status()
    progress = st.progress(0.0, text="準備下載…")
    if status["loaded"]:
        st.success(f"財務數據：已載入 {status['count']} 檔（{status['date']}）")
        if st.button("更新財務數據"):
            load_fundamentals(tickers, force=True, progress=progress)
            st.rerun()
    else:
        st.warning("財務數據：尚未載入。財務面條件與「財務體質」分析需要這份資料。")
        if st.button("載入財務數據（約 3–5 分鐘，只需做一次）"):
            load_fundamentals(tickers, force=True, progress=progress)
            st.rerun()
    fund = load_fundamentals(tickers, download=False)

    # -------------------------------------------------------------------------- parameters
    st.header("2. 指標參數")
    with st.expander("週期設定", expanded=False):
        c1, c2, c3 = st.columns(3)
        p = IndicatorParams(
            macd_fast=c1.number_input("MACD 快線", 2, 50, 12), macd_slow=c2.number_input("MACD 慢線", 5, 200, 26),
            macd_signal=c3.number_input("MACD 訊號線", 2, 50, 9),
            rsi_period=c1.number_input("RSI 週期", 2, 100, 14), mfi_period=c2.number_input("MFI 週期", 2, 100, 14),
            kdj_period=c3.number_input("KDJ 週期", 2, 100, 9),
            vwma_period=c1.number_input("VWMA 週期", 2, 200, 20), aroon_period=c2.number_input("Aroon 週期", 2, 200, 25),
            ao_slow=c3.number_input("AO 長週期", 2, 200, 34),
            ema_short=c1.number_input("EMA 短", 2, 200, 20), ema_mid=c2.number_input("EMA 中", 5, 300, 60),
            ema_long=c3.number_input("EMA 長", 10, 400, 120),
            vp_lookback=c1.number_input("VPVR 回看天數", 20, 1000, 252),
        )

    with st.expander("門檻值", expanded=False):
        c1, c2, c3 = st.columns(3)
        t = Thresholds(
            rsi_low=c1.number_input("RSI 強勢下限", 0, 100, 50), rsi_high=c2.number_input("RSI 超買上限", 0, 100, 70),
            mfi_low=c1.number_input("MFI 資金流入下限", 0, 100, 50), mfi_high=c2.number_input("MFI 過熱上限", 0, 100, 70),
            aroon_up=c1.number_input("Aroon-Up 門檻", 0, 100, 70), aroon_down=c2.number_input("Aroon-Down 門檻", 0, 100, 30),
            support=c3.selectbox("籌碼峰支撐位置", ["VAL", "POC"]),
            roe_min=c1.number_input("ROE 下限（%）", 0.0, 100.0, 15.0),
            growth_min=c2.number_input("預估 EPS 成長率下限（%）", -100.0, 1000.0, 15.0),
            growth_max=c3.number_input("預估 EPS 成長率上限（%，0 代表不設上限）", 0.0, 1000.0, 0.0) or None,
            peg_max=c1.number_input("PEG 上限", 0.0, 10.0, 0.8),
            eps_base=c2.number_input("PEG 適用的 EPS 基期下限（美元）", 0.0, 100.0, 2.0),
            debt_to_fcf_max=c2.number_input("總負債／自由現金流 上限（年）", 0.0, 50.0, 3.0),
            debt_to_equity_max=c3.number_input("負債權益比上限", 0.0, 20.0, 0.5),
        )

    # -------------------------------------------------------------------------- conditions
    st.header("3. 篩選條件")
    st.caption("「硬性條件」必須全部通過；「計分」條件用來在同一組股票中排名。")
    modes, weights = {}, {}
    for g in GROUPS:
        group_conditions = [c for c in CONDITIONS if c.group == g]
        with st.expander(g, expanded=g in ("趨勢", "量價")):
            if g == FUNDAMENTAL_GROUP and fund is None:
                st.info("財務數據尚未載入，所以這組條件目前沒有作用。請回到上方「1. 資料」按「載入財務數據」。")
            for c in group_conditions:
                modes[c.key] = st.selectbox(c.label, MODES, index=MODES.index(c.default), key=f"mode_{c.key}")
            if g != FUNDAMENTAL_GROUP or fund is not None:
                weights[g] = st.slider(f"{g} 計分權重", 0, 100, DEFAULT_WEIGHTS[g], key=f"w_{g}")

    with st.expander("買賣建議規則（原型預設，待客戶確認）"):
        ap = AdviceParams(
            buy_score=st.number_input("買進的總分門檻", 0, 100, 70),
            rsi_overbought=st.number_input("RSI 超買（建議觀望）", 50, 100, 70),
            mfi_overbought=st.number_input("MFI 資金過熱（建議觀望）", 50, 100, 80),
            stop_method=st.selectbox("停損參考的方式", STOP_METHODS),
        )

    top_n = st.slider("4. 選出檔數", 5, 30, 15)

# ============================================================================ market regime
try:
    view = assess_market(prices[BENCHMARK], load_macro(force=refresh), load_vix(force=refresh))
    macro_error = None if view.signals else "總體經濟資料不完整，暫時無法判斷大盤環境。"
except Exception as exc:
    view, macro_error = None, f"無法取得總體經濟資料（{exc}），大盤環境與總體面條件暫不使用。"
if macro_error:
    st.sidebar.warning(macro_error)

# ============================================================================ screen
snapshot = build_snapshot(prices, p, spy=prices.get(BENCHMARK))
snapshot = snapshot.drop(index=BENCHMARK, errors="ignore")
snapshot = snapshot.join(universe.set_index("ticker")[["name", "sector"]], how="left")
if view is not None:
    snapshot["sector_favor"] = snapshot["sector"].isin(view.favor_sectors).astype(float)
if fund is not None:
    snapshot = snapshot.join(fund[FUND_COLS], how="left")
out = run_screen(snapshot, modes, weights, t, top_n=top_n)
advice = advise_all(out["all"], out, t, ap, view)

breadth = snapshot["above_sma200"].dropna()
tab_market, tab_result, tab_detail, tab_stats, tab_help = st.tabs(["大盤環境", "選股結果", "個股詳情", "條件統計", "指標說明"])

with tab_market:
    if view is None:
        st.error(macro_error)
    else:
        c1, c2, c3, c4 = st.columns(4)
        icon = VERDICT_ICON[view.verdict]
        low, high = view.position_range
        c1.metric("大盤環境", f"{icon} {view.verdict}", f"綜合分數 {view.score:+d}", delta_color="off")
        c2.metric("景氣階段（美林時鐘）", view.stage, f"經濟{'成長' if view.growth_up else '走弱'}、通膨{'上升' if view.inflation_up else '降溫'}",
                  delta_color="off")
        c3.metric("建議總持股比例", f"{low:.0%} – {high:.0%}", "原型預設，待客戶確認", delta_color="off")
        c4.metric("市場廣度", f"{breadth.mean():.0%}", "成分股站上 200 日均線的比例" if len(breadth) else "資料不足", delta_color="off")
        st.caption(f"總體數據日期：{view.as_of or '—'}")
        st.info(view.stage_note)

        left, right = st.columns([3, 2])
        with left:
            st.subheader("判斷依據")
            st.dataframe(pd.DataFrame(view.signals), width="stretch", hide_index=True)
        with right:
            st.subheader("目前階段的順風產業")
            st.write("、".join(sorted(view.favor_sectors)))
            counts = snapshot.assign(favor=snapshot["sector"].isin(view.favor_sectors)).groupby(["sector", "favor"]).size()
            table = counts.rename("檔數").reset_index()
            table["產業順逆風"] = table["favor"].map({True: "順風", False: "逆風"})
            st.dataframe(table.drop(columns="favor").pivot(index="sector", columns="產業順逆風", values="檔數").fillna(0).astype(int)
                         .reset_index(), width="stretch", hide_index=True)
        st.caption("順風／中性／逆風的門檻、建議持股比例與各階段的順風產業，皆為原型預設；客戶文件只列出要追蹤的指標，尚未提供判斷規則。")

with tab_result:
    picked = out["picked"]
    if len(picked) < top_n:
        st.warning(f"通過全部硬性條件的股票只有 {len(picked)} 檔，少於設定的 {top_n} 檔。可參考下方「只差一項條件」的備選名單，或把部分硬性條件改為「計分」。")
    else:
        st.success(f"通過全部硬性條件並完成排名，共列出 {len(picked)} 檔。")
    st.subheader("選股結果")
    st.dataframe(display_frame(picked, advice), width="stretch", hide_index=True)
    st.download_button("下載 CSV", picked.join(advice).to_csv().encode("utf-8"), file_name="screen_result.csv", mime="text/csv")
    if len(out["alternates"]):
        st.subheader("備選：只差一項硬性條件")
        st.dataframe(display_frame(out["alternates"], advice), width="stretch", hide_index=True)
    st.caption("「建議」欄位的規則見「指標說明」分頁；停損僅為參考價位，非即時停損監控。")

with tab_detail:
    ordered = list(picked.index) + [tk for tk in out["all"].index if tk not in picked.index]
    names = {tk: f"{tk} ｜ {universe.set_index('ticker')['name'].get(tk, '')}" for tk in ordered}
    choice = st.selectbox("選擇股票", ordered, format_func=lambda tk: names.get(tk, tk))

    # 1. conclusion first
    a = show_advice(choice)

    # 2. full-width chart with a timeframe selector
    timeframe = st.radio("K 線週期", list(TIMEFRAMES), horizontal=True)
    with st.spinner(f"載入 {choice} 的{timeframe}資料…"):
        bars = load_bars(choice, timeframe, prices[choice])
    if bars is None or bars.empty:
        st.warning("這檔股票沒有可用的價格資料。")
    else:
        shown = bars.tail(TIMEFRAMES[timeframe]["bars"])
        st.caption(
            f"{timeframe}：每一根 K 棒代表{TIMEFRAMES[timeframe]['unit']}，顯示最近 {len(shown)} 根"
            f"（{shown.index[0].date()} ～ {shown.index[-1].date()}）。選股與買賣建議皆以日線計算。")
        if len(bars) < MIN_INDICATOR_BARS:
            st.caption(f"{timeframe}的資料只有 {len(bars)} 根，不足以計算技術指標，僅顯示 K 線與成交量。")
        extra = st.multiselect("附加指標", EXTRA_INDICATORS, default=["RSI"])
        st.plotly_chart(stock_chart(bars, choice, p, extra, theme=dict(st.context.theme), timeframe=timeframe), width="stretch")

    # 3. the signals behind the advice
    left, right = st.columns(2)
    with left:
        st.markdown(f"**轉強訊號（{len(a['buys'])}）**")
        for s in a["buys"]:
            st.markdown(f"- {s}")
        if not a["buys"]:
            st.caption("目前沒有轉強訊號。")
    with right:
        st.markdown(f"**轉弱訊號（{len(a['sells'])}）**")
        for s in a["sells"]:
            st.markdown(f"- {s}")
        if not a["sells"]:
            st.caption("目前沒有轉弱訊號。")
    if a["unmet_hard"]:
        st.markdown("**尚未通過的必要條件**")
        for s in a["unmet_hard"]:
            st.markdown(f"- {s}")

    st.subheader("財務體質")
    with st.spinner("載入年度財報…"):
        yearly = load_statements(choice)
    st.markdown("**客戶財務門檻檢核**")
    st.table(fund_checklist(out["all"].loc[choice], out["met"] if out["fundamentals_used"] else None, choice, t, yearly))
    st.markdown("**年度趨勢（最近 5 個會計年度）**")
    table = format_yearly(yearly)
    if table is None:
        st.info("這檔股票沒有可用的年度財報資料。")
    else:
        st.table(table)
    st.markdown("**技術面條件達成表**")
    st.table(checklist(out, choice, t))

with tab_stats:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("各條件通過檔數")
        stats = pd.DataFrame([{"類別": c.group, "條件": c.label, "模式": out["effective_modes"][c.key],
                               "通過檔數": n, "占股票池": f"{n / len(snapshot):.0%}"} for c, n in out["per_condition"]])
        st.dataframe(stats, width="stretch", hide_index=True)
    with c2:
        st.subheader("硬性條件逐層篩選")
        steps = [{"步驟": i + 1, "新增條件": c.label, "剩餘檔數": n} for i, (c, n) in enumerate(out["funnel"])]
        if steps:
            st.dataframe(pd.DataFrame(steps), width="stretch", hide_index=True)
            st.bar_chart(pd.DataFrame(steps).set_index("步驟")["剩餘檔數"])
        else:
            st.info("目前沒有硬性條件，所有股票都會進入排名。")
        fund_conditions = [c for c in CONDITIONS if c.group == FUNDAMENTAL_GROUP]
        if fund is None:
            st.info("財務面條件目前沒有作用，因為財務數據尚未載入。請在左側「1. 資料」按「載入財務數據」，完成後財務面條件會自動加入計分。")
        elif all(out["effective_modes"][c.key] == OFF for c in fund_conditions):
            st.info("財務數據已載入，但 5 項財務條件都設為「不使用」。可在左側「3. 篩選條件 → 財務」改回「計分」或「硬性條件」。")
        if view is None:
            st.info("總體面條件目前沒有作用，因為總體經濟資料無法取得。")

def small_font(block: str) -> None:
    """Render an HTML block at the same font size as the data tables (the default text is larger)."""
    css = ("<style>.small-font, .small-font th, .small-font td, .small-font li {font-size: 0.875rem; line-height: 1.5;}"
           ".small-font table {width: 100%; table-layout: fixed; border-collapse: collapse;}"
           ".small-font th, .small-font td {vertical-align: top; overflow-wrap: anywhere; padding: 0.4rem 0.6rem;"
           "border-bottom: 1px solid rgba(128, 128, 128, 0.35);}"
           ".small-font th {font-weight: 600; border-bottom-width: 2px;}"
           ".small-font th:first-child, .small-font td:first-child {white-space: nowrap; text-align: center;}"
           ".small-font ul {margin: 0; padding-left: 1.2rem;} .small-font li {margin-bottom: 0.35rem;}</style>")
    st.markdown(f"{css}<div class='small-font'>{block}</div>", unsafe_allow_html=True)


def question_table_html() -> str:
    head = "".join(f"<th style='width:{w}'>{h}</th>" for h, w in (("#", "5%"), ("問題", "25%"), ("為什麼問", "33%"), ("建議回答", "37%")))
    rows = "".join(
        f"<tr><td>{i}</td><td>{html.escape(q)}</td><td>{html.escape(why)}</td><td>{html.escape(ans)}</td></tr>"
        for i, (q, why, ans) in enumerate(QUESTIONS, 1))
    return f"<table><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>"


def bullet_list_html(markdown_bullets: str) -> str:
    """'- **title**：text' lines of NOTES -> an HTML list."""
    items = []
    for line in markdown_bullets.strip().splitlines():
        line = line.strip()
        if not line.startswith("- "):
            continue
        body = html.escape(line[2:])
        body = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", body)
        items.append(f"<li>{body}</li>")
    return "<ul>" + "".join(items) + "</ul>"


with tab_help:
    st.subheader("需與客戶確認的規格問題")
    st.caption("「建議回答」是原型提出的建議，客戶確認後再調整系統。")
    small_font(question_table_html())
    st.divider()
    st.subheader("原型與客戶定義的差異")
    small_font(bullet_list_html(NOTES))
    st.divider()
    st.subheader("技術指標（客戶文件第四節）")
    st.dataframe(pd.DataFrame(HELP_TECH), width="stretch", hide_index=True)
    st.subheader("財務與總體名詞")
    st.dataframe(pd.DataFrame(HELP_FIN), width="stretch", hide_index=True)
