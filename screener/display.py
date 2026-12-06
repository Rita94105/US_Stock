"""Display tables of the screener app.

Text columns are built from plain Python strings (list comprehensions) rather than by adding
or mapping pandas columns: with Arrow-backed strings (pandas >= 3) adding a string column to a
numeric one fails, and `Series.map` returns the untouched numeric column when the frame is empty
(e.g. no stock passes every strict condition).
"""
import pandas as pd

VALUE_COLS = {
    "close": ("收盤價", 2), "rsi": ("RSI", 1), "mfi": ("MFI", 1), "aroon_up": ("Aroon-Up", 0), "aroon_down": ("Aroon-Down", 0),
    "dif": ("MACD DIF", 2), "dea": ("MACD DEA", 2), "ao": ("AO", 2), "coppock": ("Coppock", 1),
    "ret_3m": ("3 個月報酬", "percent"), "rs_3m": ("3 個月相對 SPY", "percent"),
    "roe": ("ROE", "percent"), "eps_growth": ("預估 EPS 成長率", "percent"), "peg": ("PEG", 2),
    "debt_to_fcf": ("總負債／自由現金流", 1), "debt_to_equity": ("負債權益比", 2), "forward_pe": ("預估本益比", 1),
}
SEC_COLS = {"sec_roe": ("5 年平均 ROE（SEC）", "percent"), "sec_roic": ("ROIC（SEC）", "percent"),
            "sec_debt_fcf": ("總負債／自由現金流（SEC）", 1), "sec_de": ("負債權益比（SEC）", 2),
            "sec_ocf_ni": ("營業現金流／淨利（SEC）", 2), "eps_growth": ("預估 EPS 成長率", "percent"), "peg": ("PEG", 2)}
PROTOTYPE_ONLY_COLS = ("roe", "eps_growth", "peg", "debt_to_fcf", "debt_to_equity")


def fmt(fmt_type, v) -> str:
    if v is None or pd.isna(v):
        return "—"
    return f"{v * 100:.1f}%" if fmt_type == "percent" else f"{round(v, fmt_type):,}"


def display_frame(frame: pd.DataFrame, advice: pd.DataFrame | None, strict: bool = False) -> pd.DataFrame:
    """The result table shown in the app / written to the CSV download."""
    d = pd.DataFrame(index=frame.index)
    if "rank" in frame:
        d["排名"] = frame["rank"]
    d["代碼"] = [str(tk) for tk in frame.index]
    d["公司"] = ["" if pd.isna(v) else str(v) for v in frame["name"]]
    sectors = ["" if pd.isna(v) else str(v) for v in frame["sector"]]
    if "sector_favor" in frame:
        d["產業"] = [s + ("" if pd.isna(f) else ("（順風）" if f == 1 else "（逆風）"))
                     for s, f in zip(sectors, frame["sector_favor"])]
    else:
        d["產業"] = sectors
    if advice is not None:
        a = advice.loc[frame.index]
        d["建議"] = [f"{act}（{lvl}）" if lvl != "—" else str(act) for act, lvl in zip(a["advice"], a["advice_level"])]
        d["轉弱訊號"] = [str(int(v)) for v in a["sell_signals"]]
        d["籌碼峰支撐（參考）" if strict else "停損參考"] = [fmt(2, v) for v in a["stop_ref"]]
    d["總分"] = ["—" if pd.isna(v) else int(round(v)) for v in frame["score"]]
    if strict:
        d["必要條件"] = [f"{int(m)}/{int(t)}" for m, t in zip(frame["hard_met"], frame["hard_total"])]
    else:
        d["硬性條件"] = [f"{int(m)}/{int(t)}" for m, t in zip(frame["hard_met"], frame["hard_total"])]
        d["計分條件"] = [f"{int(m)}/{int(t)}" for m, t in zip(frame["score_met"], frame["score_total"])]
    for col, (label, fmt_type) in VALUE_COLS.items():
        if col in frame and not (strict and col in PROTOTYPE_ONLY_COLS):
            d[label] = [fmt(fmt_type, v) for v in frame[col]]
    if strict:
        for col, (label, fmt_type) in SEC_COLS.items():
            if col in frame:
                d[label] = [fmt(fmt_type, v) for v in frame[col]]
    return d.reset_index(drop=True)
