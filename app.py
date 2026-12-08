"""S&P 500 screener built from the client's analysis model (2026-11-04 version).

Two rule sets can be shown (sidebar "規則版本"):
  原型版      the first prototype: the document's 4-step table as hard conditions + a scoring model
  文件嚴格版  every condition in the document's (stricter) text, document sell events, and the
              financial thresholds from point-in-time SEC filings

Run from the project folder:  streamlit run app.py
"""
import warnings

warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st

from screener.advice import STOP_METHODS, AdviceParams, advise, advise_all
from screener.backtest_data import fetch_sp500_history
from screener.charts import EXTRA_INDICATORS, MIN_INDICATOR_BARS, TIMEFRAMES, stock_chart
from screener.data import BENCHMARK, fundamentals_status, load_bars, load_fundamentals, load_prices, load_statements, load_universe
from screener.display import display_frame
from screener.finance import format_yearly, fund_checklist
from screener.indicators import IndicatorParams, build_snapshot
from screener.market import STAGE_SECTORS, VERDICT_ICON, assess_market, load_macro, load_vix
from screener.screen import (CONDITIONS, DEFAULT_WEIGHTS, FUNDAMENTAL_GROUP, GROUPS, HARD, MACRO_GROUP, MODES, OFF,
                             SCORE, Thresholds, checklist, run_screen)
from screener.sec_fundamentals import STEPS_FILE, ensure_fund_steps, latest_fund_state
from screener.strict_rules import (FUND_LABELS, latest_sell_events, run_strict_screen, strict_advise_all,
                                   strict_checklist)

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

FUND_COLS = ["roe", "return_on_capital", "eps_growth", "peg", "trailing_eps", "debt_to_fcf", "debt_to_equity", "forward_pe",
             "trailing_pe", "gross_margin", "operating_margin", "profit_margin", "revenue_growth", "price_to_book", "ev_to_ebitda"]


ADVICE_ICON = {"買進": "🟢", "觀望": "🟡", "賣出／減碼": "🔴"}

# --------------------------------------------------------------------------- backtest summary (source: CLIENT_REPORT_BACKTEST.md)
BT_CRITERIA = [
    {"驗收項目": "年化報酬", "標準": "高於 SPY", "為什麼": "直接買進並持有 SPY 不需要任何選股，模型至少要勝過它才有使用的價值"},
    {"驗收項目": "扣除交易成本後的年化報酬", "標準": "每次買賣來回成本 0.15%，扣掉之後仍高於 SPY", "為什麼": "模型的買賣愈頻繁，成本影響愈大"},
    {"驗收項目": "夏普比率", "標準": "高於 SPY", "為什麼": "每承擔一分風險換到的報酬，要比大盤好"},
    {"驗收項目": "最大下跌幅度", "標準": "小於 SPY", "為什麼": "模型若不能提高報酬，至少要能減少虧損"},
    {"驗收項目": "勝率或盈虧比", "標準": "勝率高於 50%，或盈虧比高於 1.5", "為什麼": "獲利的交易要夠多，或單次獲利要夠大"},
    {"驗收項目": "報酬差異是否可信", "標準": "統計檢定的 p 值小於 0.05", "為什麼": "排除「只是運氣好」的可能"},
    {"驗收項目": "是否只是巧合", "標準": "過度擬合機率（PBO）低於 20%", "為什麼": "測試很多種設定後，最好的那個常常只是巧合"},
    {"驗收項目": "是否只是嘗試多次後的僥倖", "標準": "Deflated Sharpe Ratio 高於 0.95", "為什麼": "依嘗試的次數校正夏普比率"},
]
BT_ACCEPT_PROTOTYPE = [
    {"驗收項目": "年化報酬", "模型的表現": "+3.9%（SPY +17.9%）", "結果": "未達成"},
    {"驗收項目": "扣除來回成本 0.15% 後", "模型的表現": "+5.8%（SPY +17.9%）", "結果": "未達成"},
    {"驗收項目": "夏普比率", "模型的表現": "0.37（SPY 1.15）", "結果": "未達成"},
    {"驗收項目": "最大下跌幅度", "模型的表現": "-21.4%（SPY -19.0%）", "結果": "未達成"},
    {"驗收項目": "勝率 / 盈虧比", "模型的表現": "35% / 1.12", "結果": "未達成"},
    {"驗收項目": "p 值", "模型的表現": "0.97", "結果": "未達成"},
    {"驗收項目": "PBO", "模型的表現": "50%", "結果": "未達成"},
    {"驗收項目": "Deflated Sharpe Ratio", "模型的表現": "0.17 到 0.37", "結果": "未達成"},
]
BT_ACCEPT_STRICT = [
    {"驗收項目": "年化報酬", "模型的表現": "+2.6%（SPY +12.2%）", "結果": "未達成"},
    {"驗收項目": "扣除交易成本後", "模型的表現": "+2.6%（已扣除每次來回 0.30% 的成本）", "結果": "未達成"},
    {"驗收項目": "夏普比率", "模型的表現": "0.48（SPY 0.77）", "結果": "未達成"},
    {"驗收項目": "最大下跌幅度", "模型的表現": "-12.2%（SPY -25.4%）", "結果": "達成"},
    {"驗收項目": "勝率 / 盈虧比", "模型的表現": "49% / 1.20", "結果": "未達成"},
    {"驗收項目": "p 值", "模型的表現": "0.95", "結果": "未達成"},
    {"驗收項目": "PBO", "模型的表現": "50%", "結果": "未達成"},
    {"驗收項目": "Deflated Sharpe Ratio", "模型的表現": "0.27", "結果": "未達成"},
]
BT_VERSIONS = [
    {"項目": "選股條件", "原型版": "文件步驟表的 5 個條件為必要條件，文件文字敘述中較嚴格的條件只用來計分",
     "文件嚴格版": "文件文字敘述的全部 6 個條件都是必要條件（文字敘述比步驟表嚴格）"},
    {"項目": "進場條件", "原型版": "收盤價高於 VWMA 為必要條件；EMA 與籌碼峰支撐只計分",
     "文件嚴格版": "收盤價站上 EMA20 與 EMA60，且未跌破籌碼峰支撐"},
    {"項目": "財務條件", "原型版": "7 項門檻中 5 項計分，使用 Yahoo 最新數字；回測時未使用",
     "文件嚴格版": "7 項都是必要條件；其中 5 項改用 SEC 申報資料（以申報日為準）並納入回測，預估淨利增速與 PEG 無法回測"},
    {"項目": "賣出訊號", "原型版": "9 個，檢查指標目前的「狀態」；KDJ、AO、Coppock、頂背離未實作",
     "文件嚴格版": "14 個，檢查「轉變的時點」；文件列出的每個賣出訊號都有實作"},
    {"項目": "賣出規則", "原型版": "同時出現 2 個轉弱狀態，或跌破停損參考價就賣出",
     "文件嚴格版": "兩種都測試：出現任何一個賣出訊號就賣出；同一日出現兩個才賣出。不使用停損"},
    {"項目": "持股與資金", "原型版": "每週重新選股取前 15 名，每檔相同金額，不在名單中的持股賣出",
     "文件嚴格版": "每檔投入總資金的 1/15，選不到就保留現金；持股只因賣出訊號出場"},
    {"項目": "測試方式", "原型版": "83 種設定（含參數調整），並用前後段驗證",
     "文件嚴格版": "8 個事先指定的版本，全部列出、不挑選"},
]
BT_PROTOTYPE_YEARS = [
    {"年度": "2021", "原型版": "-1.5%", "SPY": "+27.0%"}, {"年度": "2022", "原型版": "-20.4%", "SPY": "-19.5%"},
    {"年度": "2023", "原型版": "-7.1%", "SPY": "+24.3%"}, {"年度": "2024", "原型版": "-3.4%", "SPY": "+23.3%"},
    {"年度": "2025", "原型版": "-15.8%", "SPY": "+16.4%"}, {"年度": "2026", "原型版": "+8.1%", "SPY": "+6.8%"},
]
BT_PROTOTYPE_FINDINGS = [
    "**沒有任何一種設定勝過 SPY。** 54 種組合設定的年化報酬與夏普比率勝過 SPY 的都是 0 個。",
    "**買賣太頻繁。** 每年買賣金額約為資金的 85 倍，手續費每提高 0.1%，年化報酬就減少約 8 到 9 個百分點。",
    "**不收手續費也沒有優勢。** 年化報酬只有 +1.2%，SPY 為 +12.2%，選出的股票本身表現並沒有比大盤好。",
    "**「RSI 小於 70」傷害最大。** 拿掉後年化報酬從 -7.3% 改善到 -2.3%，但仍然虧損。",
]
BT_STRICT_RESULTS = [
    {"賣出規則": "任一訊號", "執行頻率": "每週", "財務條件": "只用技術面", "年化報酬": "-8.9%", "夏普比率": "-1.41",
     "最大下跌幅度": "-44.3%", "平均投入股市的資金": "24%", "勝率": "41%"},
    {"賣出規則": "兩個訊號", "執行頻率": "每週", "財務條件": "只用技術面", "年化報酬": "-2.3%", "夏普比率": "-0.18",
     "最大下跌幅度": "-20.2%", "平均投入股市的資金": "47%", "勝率": "42%"},
    {"賣出規則": "任一訊號", "執行頻率": "每月", "財務條件": "只用技術面", "年化報酬": "-0.2%", "夏普比率": "-0.03",
     "最大下跌幅度": "-11.9%", "平均投入股市的資金": "6%", "勝率": "46%"},
    {"賣出規則": "兩個訊號", "執行頻率": "每月", "財務條件": "只用技術面", "年化報酬": "+2.6%", "夏普比率": "0.48",
     "最大下跌幅度": "-12.2%", "平均投入股市的資金": "15%", "勝率": "49%"},
    {"賣出規則": "任一訊號", "執行頻率": "每週", "財務條件": "加 5 項財務門檻", "年化報酬": "+0.2%", "夏普比率": "0.16",
     "最大下跌幅度": "-3.3%", "平均投入股市的資金": "2%", "勝率": "47%"},
    {"賣出規則": "兩個訊號", "執行頻率": "每週", "財務條件": "加 5 項財務門檻", "年化報酬": "+0.2%", "夏普比率": "0.09",
     "最大下跌幅度": "-5.6%", "平均投入股市的資金": "4%", "勝率": "43%"},
    {"賣出規則": "任一訊號", "執行頻率": "每月", "財務條件": "加 5 項財務門檻", "年化報酬": "+0.5%", "夏普比率": "0.66",
     "最大下跌幅度": "-0.8%", "平均投入股市的資金": "0.5%", "勝率": "61%"},
    {"賣出規則": "兩個訊號", "執行頻率": "每月", "財務條件": "加 5 項財務門檻", "年化報酬": "+0.4%", "夏普比率": "0.29",
     "最大下跌幅度": "-2.5%", "平均投入股市的資金": "1%", "勝率": "52%"},
]
BT_STRICT_FINDINGS = [
    "**8 個版本全部輸給 SPY 的 +12.2%。**",
    "**大部分資金是閒置的。** 嚴格條件下同時符合的股票很少，持股又很快因為賣出訊號出場，只用技術面條件的版本平均只有 6% 到 47% 的資金投入股市。",
    "**投入股市的資金是虧損的。** 以「任一訊號、每週、只用技術面」為例，6 年內進出 2,630 次，平均每次虧損 0.31%，約等於一次來回的交易成本。",
    "**加上財務條件後幾乎沒有股票可買。** S&P 500 成分股中平均只有 4.8% 同時符合 5 項財務門檻，每次篩選平均只有 0.6 檔同時符合技術面與財務條件。",
]
# ---- why each version trails SPY (ablation.py / strict_ablation.py; numbers as in CLIENT_REPORT_BACKTEST.md sections 11-12)
BT_PROTOTYPE_GAP = [
    {"步驟": "買入持有 SPY", "年化報酬": "+12.2%", "比上一步少了多少": "—", "佔總落差": "—"},
    {"步驟": "SPY，固定只持有原型版平均投入股市的資金比例", "年化報酬": "+10.8%", "比上一步少了多少": "1.3", "佔總落差": "7%"},
    {"步驟": "SPY，按原型版每一天實際投入股市的資金比例", "年化報酬": "+7.8%", "比上一步少了多少": "2.8", "佔總落差": "15%"},
    {"步驟": "原型版選出的股票，不計手續費與滑價", "年化報酬": "+5.6%", "比上一步少了多少": "2.0", "佔總落差": "10%"},
    {"步驟": "原型版（計入手續費與滑價）", "年化報酬": "-7.3%", "比上一步少了多少": "13.0", "佔總落差": "68%"},
    {"步驟": "合計", "年化報酬": "—", "比上一步少了多少": "19.1", "佔總落差": "100%"},
]
BT_PROTOTYPE_GAP_NOTES = [
    "**交易成本佔 68%，是最大的原因。** 每年賣出約 711 次，每次賣出的交易成本約 0.31%（買進和賣出各 0.15%）。每年買賣的金額平均約為資金的 87 倍。",
    "**現金佔 22%。** 原型版平均有 12% 的資金是現金，這部分佔 7%。另外 15% 來自持有現金的時機：SPY 上漲的日子，前一天收盤時原型版平均投入股市的資金是 87.0%；SPY 下跌的日子是 88.8%。",
    "**選股佔 10%。** 不計手續費與滑價，原型版的年化報酬是 +5.6%，低於 SPY 按同樣投入比例計算的 +7.8%。",
    "**不是因為大型股表現特別好。** 成分股的等權重指數（每一檔成分股金額相同，不計成本）年化報酬 +10.7%，SPY 是 +12.2%，只差 1.5 個百分點。",
    "「不收手續費時 +1.2%」仍然計入每次買賣各 0.05% 的滑價；這裡的 +5.6% 是手續費與滑價都不計。",
]
BT_PROTOTYPE_ABLATION = [
    {"改動": "預設規則", "年化報酬": "-7.3%", "和預設的差（百分點）": "—", "相鄰兩週名單的重疊比例": "15%"},
    {"改動": "不計手續費與滑價", "年化報酬": "+5.6%", "和預設的差（百分點）": "+12.9", "相鄰兩週名單的重疊比例": "15%"},
    {"改動": "拿掉「RSI 小於 70」", "年化報酬": "-2.3%", "和預設的差（百分點）": "+5.0", "相鄰兩週名單的重疊比例": "18%"},
    {"改動": "「RSI 小於 70」改為計分", "年化報酬": "-3.3%", "和預設的差（百分點）": "+3.9", "相鄰兩週名單的重疊比例": "17%"},
    {"改動": "拿掉「MFI 大於 50」", "年化報酬": "-7.1%", "和預設的差（百分點）": "+0.1", "相鄰兩週名單的重疊比例": "15%"},
    {"改動": "「MFI 大於 50」改為計分", "年化報酬": "-4.2%", "和預設的差（百分點）": "+3.0", "相鄰兩週名單的重疊比例": "16%"},
    {"改動": "拿掉「價格高於 VWMA」", "年化報酬": "-7.6%", "和預設的差（百分點）": "-0.4", "相鄰兩週名單的重疊比例": "15%"},
    {"改動": "「價格高於 VWMA」改為計分", "年化報酬": "-5.3%", "和預設的差（百分點）": "+2.0", "相鄰兩週名單的重疊比例": "15%"},
    {"改動": "拿掉「MACD 趨勢」", "年化報酬": "-7.0%", "和預設的差（百分點）": "+0.2", "相鄰兩週名單的重疊比例": "16%"},
    {"改動": "「MACD 趨勢」改為計分", "年化報酬": "-7.5%", "和預設的差（百分點）": "-0.2", "相鄰兩週名單的重疊比例": "14%"},
    {"改動": "拿掉「Aroon-Up 大於 70」", "年化報酬": "-9.9%", "和預設的差（百分點）": "-2.6", "相鄰兩週名單的重疊比例": "15%"},
    {"改動": "「Aroon-Up 大於 70」改為計分", "年化報酬": "-8.0%", "和預設的差（百分點）": "-0.7", "相鄰兩週名單的重疊比例": "15%"},
    {"改動": "五個必要條件全部改為計分", "年化報酬": "-0.7%", "和預設的差（百分點）": "+6.6", "相鄰兩週名單的重疊比例": "18%"},
    {"改動": "只保留五個必要條件，不計分", "年化報酬": "-1.5%", "和預設的差（百分點）": "+5.7", "相鄰兩週名單的重疊比例": "24%"},
    {"改動": "改為每月重新選股一次", "年化報酬": "+3.4%", "和預設的差（百分點）": "+10.6", "相鄰兩週名單的重疊比例": "4%"},
    {"改動": "不使用任何條件，只依近 3 個月相對 SPY 的強度取前 15 檔", "年化報酬": "+15.4%", "和預設的差（百分點）": "+22.7", "相鄰兩週名單的重疊比例": "71%"},
]
BT_PROTOTYPE_ABLATION_NOTES = [
    "**名單每週幾乎整批換掉。** 相鄰兩週的名單只有 15% 相同。每週五通過全部五個必要條件的股票平均有 103 檔，從中取 15 檔；隨機挑選的重疊比例平均也是 15%（15 ÷ 103）。"
    "計分排名選出來的名單，週與週之間幾乎沒有延續性。",
    "**「RSI 小於 70」是拿掉後改善最多的條件**（+5.0 個百分點）。它排除了 26% 的候選股票（RSI 在 70 以上的），而這些股票之後 21 個交易日的報酬並沒有比較差；"
    "但兩者只差 0.1 到 0.3 個百分點，不足以完全解釋 5 個百分點的改善。",
    "**「Aroon-Up 大於 70」是唯一拿掉後結果變差的條件**（-2.6 個百分點）。",
    "**五個必要條件本身幾乎沒有分辨能力。** 通過與沒通過某個條件的股票，之後 5、10、21 個交易日的報酬差異都在 1.2% 以內，而且方向不一致。",
    "**對照組的結果最好，但不能直接採用。** 只依近 3 個月相對強度取前 15 檔，年化報酬 +15.4%，但它和 SPY 的差異在統計上不明顯，而且只是單一設定的結果。",
]
BT_PROTOTYPE_EXITS = [
    {"出場原因": "下一次篩選時不在前 15 名", "次數": "2,328", "佔賣出金額": "62%", "損益率（不計成本）": "+2.20%", "損益率（計成本）": "+1.87%", "平均持有天數": "5.7"},
    {"出場原因": "出現兩個轉弱狀態", "次數": "1,417", "佔賣出金額": "36%", "損益率（不計成本）": "-3.54%", "損益率（計成本）": "-3.80%", "平均持有天數": "4.1"},
    {"出場原因": "重新選股時調整金額", "次數": "446", "佔賣出金額": "1%", "損益率（不計成本）": "+3.57%", "損益率（計成本）": "+3.01%", "平均持有天數": "5.9"},
    {"出場原因": "跌破停損參考價", "次數": "9", "佔賣出金額": "0%", "損益率（不計成本）": "+0.59%", "損益率（計成本）": "+0.26%", "平均持有天數": "1.4"},
]
BT_PROTOTYPE_EXIT_NOTES = [
    "**因為排名掉出前 15 名而賣出的股票，其實是賺錢的**（不計成本 +2.20%）。這一類賣出佔賣出金額的 62%，主要是付出交易成本。",
    "**因為「兩個轉弱狀態」賣出的股票，不計成本就虧損 3.54%**，也就是賣出訊號出現時股價已經下跌。",
    "**賣出之後，被賣掉的股票表現和 SPY 相差不大。** 「兩個轉弱狀態」的賣出之後 21 個交易日，被賣掉的股票比 SPY 少漲 0.45%；因為排名變動的賣出則是 +0.08%。",
    "平均持有 5.2 個交易日，84% 的賣出發生在建立部位後 5 個交易日內。",
]
BT_STRICT_GAP = [
    {"步驟": "買入持有 SPY", "任一訊號／每週": "+12.2%", "兩個訊號／每週": "+12.2%", "任一訊號／每月": "+12.2%", "兩個訊號／每月": "+12.2%"},
    {"步驟": "SPY，固定只持有該版本平均投入股市的資金比例", "任一訊號／每週": "+3.0%", "兩個訊號／每週": "+5.9%", "任一訊號／每月": "+0.8%", "兩個訊號／每月": "+2.0%"},
    {"步驟": "SPY，按該版本每一天實際投入股市的資金比例", "任一訊號／每週": "+0.5%", "兩個訊號／每週": "+3.3%", "任一訊號／每月": "+0.2%", "兩個訊號／每月": "+1.0%"},
    {"步驟": "該版本選出的股票，不計手續費與滑價", "任一訊號／每週": "-0.4%", "兩個訊號／每週": "+4.9%", "任一訊號／每月": "+2.2%", "兩個訊號／每月": "+5.0%"},
    {"步驟": "該版本（計入手續費與滑價）", "任一訊號／每週": "-8.9%", "兩個訊號／每週": "-2.3%", "任一訊號／每月": "-0.2%", "兩個訊號／每月": "+2.6%"},
]
BT_STRICT_GAP_SOURCES = [
    {"落差來源": "現金：平均只投入一部分資金", "任一訊號／每週": "8.6", "兩個訊號／每週": "5.8", "任一訊號／每月": "10.7", "兩個訊號／每月": "9.6"},
    {"落差來源": "現金：持有現金的時機", "任一訊號／每週": "2.5", "兩個訊號／每週": "2.5", "任一訊號／每月": "0.6", "兩個訊號／每月": "1.0"},
    {"落差來源": "選股：投入的資金選到的股票", "任一訊號／每週": "0.8", "兩個訊號／每週": "-1.6", "任一訊號／每月": "-2.0", "兩個訊號／每月": "-3.9"},
    {"落差來源": "交易成本", "任一訊號／每週": "8.9", "兩個訊號／每週": "7.1", "任一訊號／每月": "2.4", "兩個訊號／每月": "2.4"},
    {"落差來源": "合計", "任一訊號／每週": "20.8", "兩個訊號／每週": "13.8", "任一訊號／每月": "11.7", "兩個訊號／每月": "9.0"},
]
BT_STRICT_GAP_NOTES = [
    "分析的對象是 8 個版本中「只用技術面條件」的 4 個。另外 4 個加上財務門檻的版本平均只有 0.5% 到 4% 的資金投入股市，結果幾乎等於持有現金。",
    "上表是每一步的年化報酬；下表是各個原因造成的落差（年化對數報酬 ×100）。選股那一列是負數時，代表投入股市的資金選到的股票表現比 SPY 好，這一段反而有幫助。",
    "**現金是最大的原因。** 四個版本中，現金造成的落差（前兩列合計）都大於其他原因。六個進場條件全部符合的股票很少，持股又很快因為賣出訊號出場。",
    "**交易成本是第二個原因，每週的版本尤其明顯。** 「任一訊號／每週」每年賣出約 445 次，平均只持有 2 個交易日。",
    "**選股不是主要問題。** 四個版本中有三個，投入股市的資金表現比 SPY 好。",
]
BT_STRICT_ENTRY_ABLATION = [
    {"進場條件": "原本的 6 個進場條件", "任一訊號／每週": "-8.9%", "兩個訊號／每週": "-2.3%", "任一訊號／每月": "-0.2%", "兩個訊號／每月": "+2.6%"},
    {"進場條件": "拿掉「MACD 水上金叉」", "任一訊號／每週": "-9.0%", "兩個訊號／每週": "-0.4%", "任一訊號／每月": "-0.2%", "兩個訊號／每月": "+2.2%"},
    {"進場條件": "拿掉「價格高於 VWMA，且 VWMA 高於 SMA」", "任一訊號／每週": "-14.1%", "兩個訊號／每週": "-0.4%", "任一訊號／每月": "-1.9%", "兩個訊號／每月": "-0.7%"},
    {"進場條件": "拿掉「Aroon-Up 大於 70 且 Aroon-Down 小於 30」", "任一訊號／每週": "-13.2%", "兩個訊號／每週": "-4.9%", "任一訊號／每月": "-1.2%", "兩個訊號／每月": "-1.4%"},
    {"進場條件": "拿掉「AO 大於 0 且持續放大」", "任一訊號／每週": "-12.5%", "兩個訊號／每週": "+1.6%", "任一訊號／每月": "-1.2%", "兩個訊號／每月": "+1.2%"},
    {"進場條件": "拿掉「RSI 與 MFI 都介於 50 到 70」", "任一訊號／每週": "-13.9%", "兩個訊號／每週": "+0.0%", "任一訊號／每月": "-1.6%", "兩個訊號／每月": "-1.0%"},
    {"進場條件": "拿掉「價格站上 EMA20 與 EMA60，且未跌破籌碼峰支撐」", "任一訊號／每週": "-8.9%", "兩個訊號／每週": "-1.7%", "任一訊號／每月": "-0.1%", "兩個訊號／每月": "+3.0%"},
    {"進場條件": "不使用進場條件（所有股票都列入，依計分排序）", "任一訊號／每週": "-11.7%", "兩個訊號／每週": "+3.1%", "任一訊號／每月": "-1.0%", "兩個訊號／每月": "+1.1%"},
]
BT_STRICT_ENTRY_NOTES = [
    "**沒有哪一個進場條件是固定的問題來源。** 同一個條件拿掉之後，在一個版本變好、在另一個版本變差。例如拿掉「AO 大於 0 且持續放大」，「任一訊號／每週」少了 3.6 個百分點，「兩個訊號／每週」卻多了 3.9 個百分點。"
    "拿掉單一條件的影響都在 -5.2 到 +3.9 個百分點之間，而且方向不一致。",
    "和對照組相比，原本的 6 個條件在 4 個版本中有 3 個讓「投入股市的資金」的報酬比較好。進場條件有發揮作用，問題主要在於符合條件的股票太少，以及賣出得太快。",
]
BT_STRICT_SELL_EVENTS = [
    {"賣出訊號": "AO 柱體在 0 軸上方由放大轉為縮短", "參與的賣出次數": "1,173", "單獨造成賣出時的損益率": "-0.47%", "賣出後 21 個交易日，被賣掉的股票比 SPY": "+0.55%"},
    {"賣出訊號": "Coppock 曲線在 0 軸上方向下彎", "參與的賣出次數": "671", "單獨造成賣出時的損益率": "-1.15%", "賣出後 21 個交易日，被賣掉的股票比 SPY": "-0.28%"},
    {"賣出訊號": "KDJ 在 80 以上出現死亡交叉", "參與的賣出次數": "451", "單獨造成賣出時的損益率": "+0.11%", "賣出後 21 個交易日，被賣掉的股票比 SPY": "+0.51%"},
    {"賣出訊號": "價格創新高但 MFI 沒有創新高（頂背離）", "參與的賣出次數": "433", "單獨造成賣出時的損益率": "+1.95%", "賣出後 21 個交易日，被賣掉的股票比 SPY": "+1.31%"},
    {"賣出訊號": "VWMA 向下跌破 SMA", "參與的賣出次數": "400", "單獨造成賣出時的損益率": "+0.39%", "賣出後 21 個交易日，被賣掉的股票比 SPY": "+2.11%"},
    {"賣出訊號": "價格創新高但 RSI 沒有創新高（頂背離）", "參與的賣出次數": "360", "單獨造成賣出時的損益率": "+2.00%", "賣出後 21 個交易日，被賣掉的股票比 SPY": "+0.51%"},
    {"賣出訊號": "MFI 跌破 50", "參與的賣出次數": "263", "單獨造成賣出時的損益率": "-0.91%", "賣出後 21 個交易日，被賣掉的股票比 SPY": "-0.10%"},
    {"賣出訊號": "MACD 出現死亡交叉", "參與的賣出次數": "218", "單獨造成賣出時的損益率": "-1.48%", "賣出後 21 個交易日，被賣掉的股票比 SPY": "-0.46%"},
]
BT_STRICT_SELL_NOTES = [
    "「任一訊號／每週」每年賣出約 445 次，平均只持有 2 個交易日，96% 的賣出發生在買進後 5 個交易日內。每次賣出的交易成本約 0.30%。",
    "「參與的賣出次數」包含與其他訊號同一天出現的情況，所以合計會超過總賣出次數。其他 6 個訊號合計參與約 241 次賣出。損益率已扣除交易成本。",
    "**多數賣出訊號出現後，股價沒有明顯的後續變化。** 被賣掉的股票在賣出後 21 個交易日的表現，和 SPY 大多相差不到 1%，但每賣出一次就要付 0.30% 的成本。",
    "**有三個訊號賣在相對高點。** 「價格創新高但 MFI 沒有創新高」、「價格創新高但 RSI 沒有創新高」、「VWMA 向下跌破 SMA」：被賣掉的股票在賣出後 21 個交易日，比 SPY 多漲 0.5% 到 2.1%。",
    "**「兩個訊號／每月」（驗收時使用的版本）每年賣出約 118 次**，平均持有 4.9 個交易日。賣出後 21 個交易日，被賣掉的股票比 SPY 少漲 0.08%，差別很小。",
]
BT_PERIOD = "2021-01-04 至 2026-12-04，共 1,488 個交易日（約 6 年）"
BT_HOW_TO_READ = [
    "**每一列是一次完整的模擬，不是多次回測的平均值。** 每個版本在整段期間內從頭到尾操作一次，表中是這一次操作六年的整體結果。",
    "**「每週」和「每月」是指模擬過程中多久尋找一次可以買進的股票。** 每週一次的版本，六年內篩選了 298 次；每月一次的版本篩選了 71 次。",
    "**年化報酬**：六年加總的報酬換算成平均每年的報酬。它不代表每一年都得到這個報酬，各年度的結果見下方「每年的報酬」。",
    "**夏普比率**：用六年中每一個交易日的報酬計算。**最大下跌幅度**：六年期間內從高點往下掉最多的一次。",
    "**平均投入股市的資金**：1,488 個交易日的平均值。**勝率**：六年期間所有賣出次數中，賺錢次數的比例。",
]
BT_WHY_SIX_YEARS = [
    "**要同時包含上漲和下跌的市場。** 2022 年 SPY 下跌 19.5%，其他年度多半上漲。只看一兩年，結果會被當年的行情左右。",
    "**要有足夠多的交易，統計才有意義。** p 值與過度擬合機率都需要足夠的樣本。",
    "**兩種版本使用同一段期間**，比較才公平。",
    "**限制：** 最早只能從 2021 年開始，因為成分股的歷史名單從 2019 年底才取得，指標計算還需要一段暖機時間。而且這六年多半是上漲行情。",
]
BT_YEARS = ["2021", "2022", "2023", "2024", "2025", "2026"]
BT_SPY_BY_YEAR = {"2021": "+27.0%", "2022": "-19.5%", "2023": "+24.3%", "2024": "+23.3%", "2025": "+16.4%", "2026": "+6.8%"}
BT_STRICT_YEARS = [
    {"賣出規則": "任一訊號", "執行頻率": "每週", "財務條件": "只用技術面", "2021": "-6.4%", "2022": "-10.1%", "2023": "-9.8%", "2024": "-10.3%", "2025": "-10.7%", "2026": "-5.0%"},
    {"賣出規則": "兩個訊號", "執行頻率": "每週", "財務條件": "只用技術面", "2021": "+4.1%", "2022": "-7.5%", "2023": "-4.4%", "2024": "+7.3%", "2025": "-13.9%", "2026": "+2.7%"},
    {"賣出規則": "任一訊號", "執行頻率": "每月", "財務條件": "只用技術面", "2021": "+3.6%", "2022": "-2.3%", "2023": "-0.3%", "2024": "-6.1%", "2025": "+4.0%", "2026": "+0.4%"},
    {"賣出規則": "兩個訊號", "執行頻率": "每月", "財務條件": "只用技術面", "2021": "+11.4%", "2022": "+0.2%", "2023": "+2.1%", "2024": "-7.8%", "2025": "+8.1%", "2026": "+2.3%"},
    {"賣出規則": "任一訊號", "執行頻率": "每週", "財務條件": "加 5 項財務門檻", "2021": "-0.7%", "2022": "+1.2%", "2023": "-0.7%", "2024": "-0.2%", "2025": "-1.6%", "2026": "+3.1%"},
    {"賣出規則": "兩個訊號", "執行頻率": "每週", "財務條件": "加 5 項財務門檻", "2021": "-1.4%", "2022": "+0.6%", "2023": "-1.9%", "2024": "+6.1%", "2025": "-3.9%", "2026": "+2.1%"},
    {"賣出規則": "任一訊號", "執行頻率": "每月", "財務條件": "加 5 項財務門檻", "2021": "+0.5%", "2022": "-0.1%", "2023": "+0.6%", "2024": "+0.4%", "2025": "+1.4%", "2026": "+0.5%"},
    {"賣出規則": "兩個訊號", "執行頻率": "每月", "財務條件": "加 5 項財務門檻", "2021": "+0.9%", "2022": "-0.2%", "2023": "-0.9%", "2024": "+1.1%", "2025": "+1.2%", "2026": "+0.1%"},
]
BT_DECISIONS = [
    {"問題": "「水上金叉」是指目前的狀態，還是最近剛交叉？", "採用的預設值": "目前的狀態：DIF 大於 DEA，而且兩者都在 0 以上",
     "說明": "若要求最近 5 個交易日內剛交叉，每天平均只剩 4 檔，10% 的日子完全選不到"},
    {"問題": "「關鍵籌碼峰支撐」是指哪一個價位？", "採用的預設值": "成交量最集中區域的下緣",
     "說明": "文件提到三個價位，沒有說明支撐是指哪一個"},
    {"問題": "預計淨利增速的上限是多少？", "採用的預設值": "不設上限", "說明": "文件寫「15% ≤ G ≤」，上限是空白的"},
    {"問題": "ROIC 怎麼計算？", "採用的預設值": "稅後營業利益 ÷（總資產 − 現金）",
     "說明": "影響很大：改用「÷（總負債 + 股東權益 − 現金）」時，ROIC 達到 12% 的公司比例從 25% 提高到 42%"},
    {"問題": "「帶量」的標準是什麼？", "採用的預設值": "成交量高於 20 日平均的 1.2 倍", "說明": "文件沒有規定數字"},
    {"問題": "「頂背離」要比較多長的期間？", "採用的預設值": "最近 60 個交易日", "說明": "文件沒有規定期間"},
    {"問題": "Coppock 曲線用日線還是週線？", "採用的預設值": "日線，與其他指標一致", "說明": "這個指標原本的設計是用月線"},
    {"問題": "選不到 10 檔時怎麼處理？", "採用的預設值": "持有較少的股票，不放寬條件", "說明": "嚴格條件下通常選不到 10 檔"},
    {"問題": "文件沒有停損，要不要停損？", "採用的預設值": "不使用停損", "說明": "改以「收盤價跌破籌碼峰支撐」作為賣出訊號"},
    {"問題": "持股賣出後，多久補買新的股票？", "採用的預設值": "每週一次（另外也測試了每月一次）", "說明": "文件沒有規定"},
    {"問題": "出現幾個賣出訊號要賣出？", "採用的預設值": "兩種都測試：任一訊號；同一日兩個訊號", "說明": "文件只列出個別訊號，沒有規定如何組合"},
    {"問題": "財務門檻是必要條件還是參考指標？", "採用的預設值": "必要條件，必須全部符合", "說明": "文件沒有明確說明"},
]
BT_CONFIRMATIONS = [
    "**選股條件有兩種寫法。** 文件的文字說明比步驟表嚴格，文件嚴格版以文字說明為準，請確認是否正確。",
    "**「加入三個技術維度」只列了兩個。** 文件只列出 EMA 均線系統與 VPVR。",
    "**預計淨利增速的上限沒有填寫。**",
    "**賣出規則沒有定義。** 文件列出個別的賣出訊號，但沒有說明出現幾個訊號要賣出，也沒有停損、資金配置、選股頻率的規定。",
    "**財務門檻是必要條件還是參考指標，沒有說明。**",
    "**大盤環境指標。** 文件要求追蹤的 PCE、GDP、非農就業、失業率、ISM PMI 尚未使用；順風／逆風的判斷門檻是我們另行設定的。",
]
BT_LIMITS = [
    "**已下市公司的資料不完整。** 677 檔曾經是成分股的公司中，有 81 檔已下市而沒有價格資料，結果仍可能比實際情況樂觀。",
    "**有兩項財務門檻沒有測試。** 預計淨利增速與 PEG 需要分析師的歷年預估，無法回測。",
    "**資料期間只有六年**，而且這六年大多以上漲為主。",
    "**建議：** 不要依照目前的規則實際買賣；請先確認上述待決問題；若要修改策略，需使用 2019 年以前的資料或模擬交易的新資料驗證，"
    "避免在同一批資料上反覆調整。",
]


def show_advice(tk: str) -> dict:
    """Advice card for one ticker; returns the advice dict for the caller."""
    row = out["all"].loc[tk]
    support = row["vp_poc"] if t.support == "POC" else row["vp_val"]
    if STRICT:
        a_row = advice.loc[tk]
        fired = [s for s in str(a_row["fired_events"]).split("、") if s]
        a = {"action": a_row["advice"], "level": a_row["advice_level"], "headline": a_row["advice_headline"],
             "notes": [str(a_row["advice_notes"])] if str(a_row["advice_notes"]) else [], "fired": fired,
             "unmet_hard": [s for s in str(a_row["unmet_hard"]).split("；") if s]}
        icon = ADVICE_ICON.get(a["action"], "")
        st.markdown(f"### {icon} 建議：{a['action']}")
        c1, c2 = st.columns([3, 2])
        with c1:
            st.write(a["headline"])
            if a["fired"]:
                st.markdown("**最新交易日出現的賣出訊號**")
                for s in a["fired"]:
                    st.markdown(f"- {s}")
                st.caption("文件嚴格版的賣出規則：出現賣出訊號後，於下一個交易日開盤賣出（任一訊號，或同一日兩個訊號，兩種規則的回測結果見「回測結果說明」）。")
            for s in a["notes"]:
                if s:
                    st.caption(s)
        with c2:
            values = [row["close"], support, row["vwma"], row["ema_short_val"], row["ema_mid_val"]]
            levels = pd.DataFrame({
                "參考價位": ["現價", f"籌碼峰支撐（{t.support}）", "VWMA", f"EMA{p.ema_short}", f"EMA{p.ema_mid}"],
                "價格": [f"{v:,.2f}" if pd.notna(v) else "—" for v in values],
                "距現價": [f"{(v / row['close'] - 1) * 100:+.1f}%" if pd.notna(v) else "—" for v in values],
            })
            st.table(levels)
            st.caption("文件沒有規定停損，文件嚴格版不使用停損；籌碼峰支撐只列為參考價位。")
        return a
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
        values = [row["close"], support, row["vwma"], row["ema_short_val"], row["ema_mid_val"], a["stop"]]
        levels = pd.DataFrame({
            "參考價位": ["現價", f"籌碼峰支撐（{t.support}）", "VWMA", f"EMA{p.ema_short}", f"EMA{p.ema_mid}", f"停損參考（{ap.stop_method}）"],
            "價格": [f"{v:,.2f}" if pd.notna(v) else "—" for v in values],
            "距現價": [f"{(v / row['close'] - 1) * 100:+.1f}%" if pd.notna(v) else "—" for v in values],
        })
        st.table(levels)
    return a


st.set_page_config(page_title="美股強勢股篩選器", page_icon="📈", layout="wide")
st.title("美股強勢股篩選器")
st.caption("依據客戶「分析模型更新 20261104 - Stock」建立：大盤環境 → 財務體質 → 技術面 → 選股與買賣建議。"
           "資料來源為 Yahoo Finance、FRED 與 SEC 公開財報。**回測結果：兩種規則版本的報酬都沒有勝過買入持有 SPY**，詳見「回測結果說明」分頁。")

# ============================================================================ sidebar: data
refresh = False
with st.sidebar:
    st.header("0. 規則版本")
    RULES = ["原型版", "文件嚴格版"]
    rules_choice = st.radio("要顯示哪一種版本的規則", RULES, index=1,
                            help="原型版：文件的步驟表當必要條件，其餘計分；文件嚴格版：文件文字敘述的全部條件都是必要條件，"
                                 "財務門檻改用 SEC 申報資料，賣出訊號為文件列出的轉變時點。")
    STRICT = rules_choice == "文件嚴格版"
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

    sec_fund = None
    if STRICT:
        st.subheader("SEC 歷史財報（文件嚴格版的財務門檻）")
        if STEPS_FILE.exists():
            cached_steps = pd.read_parquet(STEPS_FILE)
            if len(cached_steps):
                st.success(f"SEC 財報：已建立 {cached_steps['ticker'].nunique()} 檔公司、"
                           f"{len(cached_steps)} 個申報時點的財務門檻資料（快取於 .cache，重開機仍在）")
        if st.button("下載 SEC 歷史財報（約 5 分鐘，只需做一次）"):
            with st.spinner("下載並整理 SEC 公開財報…（進度見上方進度條）"):
                try:
                    if not STEPS_FILE.exists():  # steps cached -> no need to re-fetch the constituent history
                        ensure_fund_steps(fetch_sp500_history(), progress=progress)
                    st.rerun()
                except Exception as exc:
                    st.error(f"無法下載 SEC 財報：{exc}\n\n"
                             "若是 SEC 或 Internet Archive 暫時限流，稍等一兩分鐘後再按一次即可；"
                             "已成功下載的公司資料會保留在 .cache，不會重複下載。")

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
    modes, weights = {}, {}
    if STRICT:
        st.info("文件嚴格版：文件規定的 6 個技術面條件與 7 項財務門檻全部是必要條件，不能改成計分或不使用。"
                "下方的類別權重只用來決定同時通過的股票之間的排名。")
        for g in GROUPS:
            if g != FUNDAMENTAL_GROUP or fund is not None:
                weights[g] = st.slider(f"{g} 排名權重", 0, 100, DEFAULT_WEIGHTS[g], key=f"w_{g}")
        modes = {c.key: c.default for c in CONDITIONS}
    else:
        st.caption("「硬性條件」必須全部通過；「計分」條件用來在同一組股票中排名。")
        for g in GROUPS:
            group_conditions = [c for c in CONDITIONS if c.group == g]
            with st.expander(g, expanded=g in ("趨勢", "量價")):
                if g == FUNDAMENTAL_GROUP and fund is None:
                    st.info("財務數據尚未載入，所以這組條件目前沒有作用。請回到上方「1. 資料」按「載入財務數據」。")
                for c in group_conditions:
                    modes[c.key] = st.selectbox(c.label, MODES, index=MODES.index(c.default), key=f"mode_{c.key}")
                if g != FUNDAMENTAL_GROUP or fund is not None:
                    weights[g] = st.slider(f"{g} 計分權重", 0, 100, DEFAULT_WEIGHTS[g], key=f"w_{g}")

        with st.expander("買賣建議規則（原型版設定）"):
            ap = AdviceParams(
                buy_score=st.number_input("買進的總分門檻", 0, 100, 70),
                rsi_overbought=st.number_input("RSI 超買（建議觀望）", 50, 100, 70),
                mfi_overbought=st.number_input("MFI 資金過熱（建議觀望）", 50, 100, 80),
                stop_method=st.selectbox("停損參考的方式", STOP_METHODS),
            )
    if STRICT:
        ap = AdviceParams()  # not used by the strict rules (no score threshold, no stop-loss)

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
sec_state = None
if STRICT:
    from pathlib import Path
    if STEPS_FILE.exists():
        sec_state = latest_fund_state(pd.read_parquet(STEPS_FILE), prices[BENCHMARK].index[-1])
        if sec_state.empty:
            sec_state = None
    if sec_state is None:
        st.sidebar.warning("SEC 歷史財報尚未建立：5 項財務門檻暫時全部視為未通過。請回到上方按「下載 SEC 歷史財報」。")
    out = run_strict_screen(snapshot, t, sec_state, weights, top_n=top_n)
    advice = strict_advise_all(out["all"], out, latest_sell_events(prices, p, t), t)
else:
    out = run_screen(snapshot, modes, weights, t, top_n=top_n)
    advice = advise_all(out["all"], out, t, ap, view)

breadth = snapshot["above_sma200"].dropna()
tab_backtest, tab_market, tab_result, tab_detail, tab_stats, tab_help = st.tabs(
    ["回測結果說明", "大盤環境", "選股結果", "個股詳情", "條件統計", "指標說明"])

with tab_backtest:
    st.header("結論")
    st.error("**這套模型目前不建議用來實際買賣。** 2021–2026 年的回測中，兩種規則版本都沒有勝過單純持有 SPY"
             "（同期間 SPY 年化報酬 +12.2%）。模型仍可用來整理候選名單、觀察大盤環境與檢視公司財務，"
             "但「依照模型定期買進賣出」的作法，目前的數據不支持。")
    st.caption("完整內容請見專案檔案 CLIENT_REPORT_BACKTEST.md。以下依序說明：驗收標準 → 兩種版本的差異 → 測試結果 → "
               "兩種版本為什麼輸給 SPY → 需要客戶決定的問題 → 文件本身需要確認的地方。")

    st.header("一、驗收標準")
    st.markdown("客戶文件沒有說明怎樣算是「模型有效」，所以我們在回測之前先約定了下面 8 項標準。"
                "如果模型有效，應該要符合每一項。")
    st.dataframe(pd.DataFrame(BT_CRITERIA), width="stretch", hide_index=True)
    st.markdown("**達成情況**")
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("原型版")
        st.dataframe(pd.DataFrame(BT_ACCEPT_PROTOTYPE), width="stretch", hide_index=True)
        st.write("原型版使用 2023–2026 年驗證期間的數字（這段資料沒有用來挑選設定）。8 項全部沒有達成。")
    with c2:
        st.subheader("文件嚴格版")
        st.dataframe(pd.DataFrame(BT_ACCEPT_STRICT), width="stretch", hide_index=True)
        st.write("文件嚴格版以 8 個版本中年化報酬最高的一個檢查。只有「最大下跌幅度」達成，"
                 "原因是這個版本平均只有 15% 的資金投入股市。")

    st.header("二、兩種版本的差異")
    st.dataframe(pd.DataFrame(BT_VERSIONS), width="stretch", hide_index=True)

    st.header("三、測試結果")
    st.markdown(f"**回測期間：{BT_PERIOD}。** 兩種版本使用同一段期間。")
    st.markdown("#### 怎麼看這些數字")
    for s in BT_HOW_TO_READ:
        st.markdown(f"- {s}")

    st.subheader("原型版（83 種設定）")
    st.caption(f"下表是原型版預設規則在 {BT_PERIOD} 中每一年的報酬。")
    st.dataframe(pd.DataFrame(BT_PROTOTYPE_YEARS), width="stretch", hide_index=True)
    for s in BT_PROTOTYPE_FINDINGS:
        st.markdown(f"- {s}")
    st.markdown("#### 原型版為什麼輸給 SPY：總落差拆解")
    st.write("原型版預設規則的年化報酬 -7.3%，SPY +12.2%。下表一次只改變一個條件，看每一步少了多少。"
             "落差用「年化對數報酬」計算，各段可以相加，剛好等於總落差（一般的年化報酬率不能直接相加）。")
    st.dataframe(pd.DataFrame(BT_PROTOTYPE_GAP), width="stretch", hide_index=True)
    for s in BT_PROTOTYPE_GAP_NOTES:
        st.markdown(f"- {s}")
    st.markdown("#### 原型版：逐一拿掉條件的結果")
    st.write("下表每一列只改變一個地方，其餘都和預設規則相同。這些分析只用來解釋已經發生的結果，沒有挑選新的設定。")
    st.dataframe(pd.DataFrame(BT_PROTOTYPE_ABLATION), width="stretch", hide_index=True)
    for s in BT_PROTOTYPE_ABLATION_NOTES:
        st.markdown(f"- {s}")
    st.markdown("#### 原型版：出場原因")
    st.dataframe(pd.DataFrame(BT_PROTOTYPE_EXITS), width="stretch", hide_index=True)
    for s in BT_PROTOTYPE_EXIT_NOTES:
        st.markdown(f"- {s}")

    st.subheader("文件嚴格版（8 個事先指定的版本，全部列出）")
    st.caption(f"期間：{BT_PERIOD}。下表是每個版本六年的整體結果。")
    st.dataframe(pd.DataFrame(BT_STRICT_RESULTS), width="stretch", hide_index=True)
    st.markdown("**每年的報酬（8 個版本全部列出）**")
    labels = ("賣出規則", "執行頻率", "財務條件")
    years = pd.DataFrame([{"賣出規則": "SPY（買入持有）", "執行頻率": "—", "財務條件": "—", **BT_SPY_BY_YEAR}]
                         + [{k: r[k] for k in labels + tuple(BT_YEARS)} for r in BT_STRICT_YEARS],
                         columns=list(labels) + BT_YEARS)
    st.dataframe(years, width="stretch", hide_index=True)
    st.write("不同年度的結果差異很大。例如「兩個訊號、每月、只用技術面」六年平均是 +2.6%，"
             "但 2021 年是 +11.4%，2024 年是 -7.8%。在 SPY 上漲的 5 個年度中，沒有任何一個版本的報酬高於 SPY；"
             "只有在 2022 年 SPY 下跌時，8 個版本都跌得比 SPY 少，原因是它們大部分的資金是現金。")
    for s in BT_STRICT_FINDINGS:
        st.markdown(f"- {s}")
    st.markdown("#### 文件嚴格版為什麼輸給 SPY：總落差拆解")
    for s in BT_STRICT_GAP_NOTES[:2]:
        st.markdown(f"- {s}")
    st.dataframe(pd.DataFrame(BT_STRICT_GAP), width="stretch", hide_index=True)
    st.dataframe(pd.DataFrame(BT_STRICT_GAP_SOURCES), width="stretch", hide_index=True)
    for s in BT_STRICT_GAP_NOTES[2:]:
        st.markdown(f"- {s}")
    st.markdown("#### 文件嚴格版：逐一拿掉進場條件的結果")
    st.write("下表每一列只拿掉一個進場條件，其餘規則不變。最後一列是對照組：不使用任何進場條件。"
             "這些分析只用來解釋已經發生的結果，沒有挑選新的設定。")
    st.dataframe(pd.DataFrame(BT_STRICT_ENTRY_ABLATION), width="stretch", hide_index=True)
    for s in BT_STRICT_ENTRY_NOTES:
        st.markdown(f"- {s}")
    st.markdown("#### 文件嚴格版：哪些賣出訊號造成賣出")
    st.dataframe(pd.DataFrame(BT_STRICT_SELL_EVENTS), width="stretch", hide_index=True)
    for s in BT_STRICT_SELL_NOTES:
        st.markdown(f"- {s}")

    st.subheader("為什麼用這麼長的期間")
    for s in BT_WHY_SIX_YEARS:
        st.markdown(f"- {s}")

    st.header("四、需要客戶決定的問題與採用的預設值")
    st.markdown("原始文件有幾處沒有寫清楚或沒有規定。建立文件嚴格版時，我們先採用下表的預設值。"
                "**這些是我們的建議，不是客戶的決定，請客戶確認或修改。**")
    st.dataframe(pd.DataFrame(BT_DECISIONS), width="stretch", hide_index=True)

    st.header("五、文件本身需要請客戶確認的地方")
    for s in BT_CONFIRMATIONS:
        st.markdown(f"- {s}")

    st.header("六、限制與建議")
    for s in BT_LIMITS:
        st.markdown(f"- {s}")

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
            table["產業順逆風"] = ["順風" if bool(v) else "逆風" for v in table["favor"]]
            st.dataframe(table.drop(columns="favor").pivot(index="sector", columns="產業順逆風", values="檔數").fillna(0).astype(int)
                         .reset_index(), width="stretch", hide_index=True)
        st.caption("順風／中性／逆風的門檻、建議持股比例與各階段的順風產業，皆為原型預設；客戶文件只列出要追蹤的指標，尚未提供判斷規則。")

with tab_result:
    picked = out["picked"]
    if STRICT:
        n_tech = int(out["tech_met"].all(axis=1).sum())
        st.info(f"文件嚴格版：{len(snapshot)} 檔中有 {n_tech} 檔符合全部 6 個技術面條件，其中 {len(picked)} 檔同時符合 7 項財務門檻。"
                + ("" if sec_state is not None else "（SEC 歷史財報尚未建立，5 項財務門檻暫時視為未通過。）"))
        st.subheader("符合文件全部進場條件的股票")
    elif len(picked) < top_n:
        st.warning(f"通過全部硬性條件的股票只有 {len(picked)} 檔，少於設定的 {top_n} 檔。可參考下方「只差一項條件」的備選名單，或把部分硬性條件改為「計分」。")
    else:
        st.success(f"通過全部硬性條件並完成排名，共列出 {len(picked)} 檔。")
        st.subheader("選股結果")
    st.dataframe(display_frame(picked, advice, STRICT), width="stretch", hide_index=True)
    st.download_button("下載 CSV", picked.join(advice).to_csv().encode("utf-8"), file_name="screen_result.csv", mime="text/csv")
    if len(out["alternates"]):
        st.subheader("備選：符合全部技術面條件，但有財務門檻未通過" if STRICT else "備選：只差一項硬性條件")
        st.dataframe(display_frame(out["alternates"], advice, STRICT), width="stretch", hide_index=True)
    st.caption("文件嚴格版不使用停損；「轉弱訊號」欄位是最新交易日出現的文件賣出訊號個數。" if STRICT
               else "「建議」欄位的規則見「指標說明」分頁；停損僅為參考價位，非即時停損監控。")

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
    if STRICT:
        if a["unmet_hard"]:
            st.markdown("**尚未通過的必要條件**")
            for s in a["unmet_hard"]:
                st.markdown(f"- {s}")
    else:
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
    if STRICT:
        st.markdown("**文件必要條件檢核表（6 個技術面條件 + 7 項財務門檻）**")
        st.table(strict_checklist(out, choice, t))
    else:
        st.markdown("**客戶財務門檻檢核**")
        st.table(fund_checklist(out["all"].loc[choice], out["met"] if out["fundamentals_used"] else None, choice, t, yearly))
    st.markdown("**年度趨勢（最近 5 個會計年度）**")
    table = format_yearly(yearly)
    if table is None:
        st.info("這檔股票沒有可用的年度財報資料。")
    else:
        st.table(table)
    if not STRICT:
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
        if STRICT:
            st.info("文件嚴格版：7 項財務門檻都是必要條件。其中 5 項使用 SEC 申報資料，預估成長率與 PEG 使用目前的分析師預估。")
        elif fund is None:
            st.info("財務面條件目前沒有作用，因為財務數據尚未載入。請在左側「1. 資料」按「載入財務數據」，完成後財務面條件會自動加入計分。")
        elif all(out["effective_modes"][c.key] == OFF for c in fund_conditions):
            st.info("財務數據已載入，但 5 項財務條件都設為「不使用」。可在左側「3. 篩選條件 → 財務」改回「計分」或「硬性條件」。")
        if view is None:
            st.info("總體面條件目前沒有作用，因為總體經濟資料無法取得。")

with tab_help:
    st.subheader("技術指標（客戶文件第四節）")
    st.dataframe(pd.DataFrame(HELP_TECH), width="stretch", hide_index=True)
    st.subheader("財務與總體名詞")
    st.dataframe(pd.DataFrame(HELP_FIN), width="stretch", hide_index=True)
