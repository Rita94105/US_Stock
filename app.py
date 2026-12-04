"""S&P 500 screener prototype built from the client's analysis model (2026-11-04 version).

Run from the project folder:  streamlit run app.py
"""
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st

from screener.charts import EXTRA_INDICATORS, stock_chart
from screener.data import BENCHMARK, load_fundamentals, load_prices, load_universe
from screener.indicators import IndicatorParams, build_snapshot
from screener.screen import CONDITIONS, DEFAULT_WEIGHTS, GROUPS, HARD, MODES, OFF, SCORE, Thresholds, checklist, run_screen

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
    {"名詞": "美林時鐘", "白話說明": "依據經濟成長與通膨把景氣分成復甦、過熱、停滯性通膨、衰退四階段，各階段表現較好的產業不同。"},
]

NOTES = """
- **預設的硬性條件**是客戶文件中 4 步驟選股表（MACD 趨勢、價格高於 VWMA 且 MFI 大於 50、Aroon-Up 大於 70、RSI 小於 70）；其餘條件預設為計分。
- 文件的文字敘述要求所有條件同時成立，但這樣通常選不出 10–15 檔，所以原型改用「硬性條件過濾＋計分排名」。
- 財務數據為近似值：ROE 只有近四季（文件要求 5 年平均）；ROIC 與營業現金流／淨利在免費資料中沒有，因此未納入；預估成長率與 PEG 以 Yahoo 的預估 EPS 計算。
- VPVR 以固定回看天數計算（預設 252 個交易日），因為「可視範圍」會隨圖表縮放而改變。
- Coppock 曲線以日線計算；原始設計是月線。
- 股票池為目前的 S&P 500 成分股，回測時需改用歷史成分股，避免高估績效。
- 原型沒有賣出規則、部位管理與總體環境判斷，這些在客戶文件中尚未定義。
"""

st.set_page_config(page_title="美股強勢股篩選器", page_icon="📈", layout="wide")
st.title("美股強勢股篩選器（原型）")
st.caption("依據客戶「分析模型 20261104」的技術面與財務面條件建立；資料來源為 Yahoo Finance（非官方介面，僅供原型驗證）。")

# ----------------------------------------------------------------------------- data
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
    if st.button("重新下載價格"):
        prices = load_prices(tickers, force=True, progress=st.progress(0.0, text="準備下載…"))
    st.caption(f"股票池：S&P 500 共 {len(tickers)} 檔，已取得 {len(prices) - 1} 檔價格。")

    fund = load_fundamentals(tickers, download=False)
    if fund is None:
        if st.button("載入財務數據（約 3–5 分鐘，只需做一次）"):
            load_fundamentals(tickers, force=True, progress=st.progress(0.0, text="準備下載…"))
            st.rerun()
    else:
        st.caption(f"財務數據：已載入 {int(fund['roe'].notna().sum())} 檔。")
        if st.button("更新財務數據"):
            load_fundamentals(tickers, force=True, progress=st.progress(0.0, text="準備下載…"))
            st.rerun()

    # ----------------------------------------------------------------------------- parameters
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

    # ----------------------------------------------------------------------------- conditions
    st.header("3. 篩選條件")
    st.caption("「硬性條件」必須全部通過；「計分」條件用來在同一組股票中排名。")
    modes, weights = {}, {}
    for g in GROUPS:
        group_conditions = [c for c in CONDITIONS if c.group == g]
        with st.expander(f"{g}", expanded=g in ("趨勢", "量價")):
            if g == "財務" and fund is None:
                st.info("尚未載入財務數據，這組條件暫不使用。")
            for c in group_conditions:
                modes[c.key] = st.selectbox(c.label, MODES, index=MODES.index(c.default), key=f"mode_{c.key}")
            if g != "財務" or fund is not None:
                weights[g] = st.slider(f"{g} 計分權重", 0, 100, DEFAULT_WEIGHTS[g], key=f"w_{g}")

top_n = st.sidebar.slider("4. 選出檔數", 5, 30, 15)

# ----------------------------------------------------------------------------- run
snapshot = build_snapshot(prices, p, spy=prices.get(BENCHMARK))
snapshot = snapshot.drop(index=BENCHMARK, errors="ignore")
snapshot = snapshot.join(universe.set_index("ticker")[["name", "sector"]], how="left")
if fund is not None:
    snapshot = snapshot.join(fund[["roe", "return_on_capital", "eps_growth", "peg", "trailing_eps", "debt_to_fcf",
                                   "debt_to_equity", "forward_pe"]], how="left")
out = run_screen(snapshot, modes, weights, t, top_n=top_n)

tab_result, tab_detail, tab_stats, tab_help = st.tabs(["選股結果", "個股詳情", "條件統計", "指標說明"])

VALUE_COLS = {
    "close": ("收盤價", 2), "rsi": ("RSI", 1), "mfi": ("MFI", 1), "aroon_up": ("Aroon-Up", 0), "aroon_down": ("Aroon-Down", 0),
    "dif": ("MACD DIF", 2), "dea": ("MACD DEA", 2), "ao": ("AO", 2), "coppock": ("Coppock", 1),
    "ret_3m": ("3 個月報酬", "percent"), "rs_3m": ("3 個月相對 SPY", "percent"),
    "roe": ("ROE", "percent"), "eps_growth": ("預估 EPS 成長率", "percent"), "peg": ("PEG", 2),
    "debt_to_fcf": ("總負債／自由現金流", 1), "debt_to_equity": ("負債權益比", 2), "forward_pe": ("預估本益比", 1),
}


def display_frame(frame: pd.DataFrame) -> pd.DataFrame:
    d = pd.DataFrame(index=frame.index)
    if "rank" in frame:
        d["排名"] = frame["rank"]
    d["代碼"] = frame.index
    d["公司"] = frame["name"]
    d["產業"] = frame["sector"]
    d["總分"] = frame["score"].round(0).map(lambda v: "—" if pd.isna(v) else int(v))
    d["硬性條件"] = frame["hard_met"].astype(str) + "/" + frame["hard_total"].astype(str)
    d["計分條件"] = frame["score_met"].astype(str) + "/" + frame["score_total"].astype(str)
    for col, (label, fmt) in VALUE_COLS.items():
        if col not in frame:
            continue
        d[label] = frame[col].map(lambda v: "—" if pd.isna(v) else (f"{v * 100:.1f}%" if fmt == "percent" else round(v, fmt)))
    return d.reset_index(drop=True)


with tab_result:
    picked = out["picked"]
    if len(picked) < top_n:
        st.warning(f"通過全部硬性條件的股票只有 {len(picked)} 檔，少於設定的 {top_n} 檔。可參考下方「只差一項條件」的備選名單，或把部分硬性條件改為「計分」。")
    else:
        st.success(f"通過全部硬性條件並完成排名，共列出 {len(picked)} 檔。")
    st.subheader("選股結果")
    st.dataframe(display_frame(picked), width="stretch", hide_index=True)
    st.download_button("下載 CSV", picked.to_csv().encode("utf-8"), file_name="screen_result.csv", mime="text/csv")
    if len(out["alternates"]):
        st.subheader("備選：只差一項硬性條件")
        st.dataframe(display_frame(out["alternates"]), width="stretch", hide_index=True)

with tab_detail:
    ordered = list(picked.index) + [tk for tk in out["all"].index if tk not in picked.index]
    names = {tk: f"{tk} ｜ {universe.set_index('ticker')['name'].get(tk, '')}" for tk in ordered}
    choice = st.selectbox("選擇股票", ordered, format_func=lambda tk: names.get(tk, tk))
    c1, c2 = st.columns([3, 2])
    with c1:
        extra = st.multiselect("附加指標", EXTRA_INDICATORS, default=["RSI"])
        st.plotly_chart(stock_chart(prices[choice], choice, p, extra), width="stretch")
    with c2:
        st.subheader("條件達成表")
        st.dataframe(checklist(out, choice, t), width="stretch", hide_index=True)
        row = out["all"].loc[choice]
        st.caption(
            f"總分 {row['score']:.0f} ｜ 硬性條件 {row['hard_met']}/{row['hard_total']} ｜ "
            f"計分條件 {row['score_met']}/{row['score_total']} ｜ "
            f"POC {row['vp_poc']:.2f}、VAL {row['vp_val']:.2f}、VAH {row['vp_vah']:.2f}"
        )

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
        if not out["fundamentals_used"]:
            st.info("財務面條件尚未啟用：請先在左側載入財務數據。")

with tab_help:
    st.subheader("技術指標（客戶文件第四節）")
    st.dataframe(pd.DataFrame(HELP_TECH), width="stretch", hide_index=True)
    st.subheader("財務與總體名詞")
    st.dataframe(pd.DataFrame(HELP_FIN), width="stretch", hide_index=True)
    st.subheader("原型與客戶定義的差異")
    st.markdown(NOTES)
