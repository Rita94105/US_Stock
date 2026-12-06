"""Display table of the app. Regression test for the Streamlit Cloud failure: with an empty
result (no stock passes every strict condition) the table must still render, on numpy strings
(pandas 2) and on Arrow-backed strings (pandas >= 3)."""
import pandas as pd
import pytest

from screener.display import display_frame


def result_frame(n=3):
    idx = [f"T{i}" for i in range(n)]
    f = pd.DataFrame({"rank": range(1, n + 1), "name": [f"Company {i}" for i in range(n)],
                      "sector": ["Tech", None, "Health Care"][:n], "sector_favor": [0.0, 1.0, 1.0][:n],
                      "score": [91.2, 80.0, float("nan")][:n], "hard_met": [13, 12, 13][:n], "hard_total": 13,
                      "score_met": [13, 12, 13][:n], "score_total": 13, "close": [100.0, 20.5, 3.0][:n],
                      "rsi": [60.0, 55.0, 65.0][:n], "sec_roe": [0.2, 0.3, 0.1][:n], "roe": [0.1, 0.2, 0.3][:n]}, index=idx)
    a = pd.DataFrame({"advice": ["買進", "觀望", "買進"][:n], "advice_level": ["—"] * n, "sell_signals": [0, 1, 2][:n],
                      "stop_ref": [90.0, 15.0, 2.5][:n]}, index=idx)
    return f, a


@pytest.mark.parametrize("strict", [False, True])
def test_populated_table(strict):
    f, a = result_frame()
    d = display_frame(f, a, strict)
    assert list(d["產業"]) == ["Tech（逆風）", "（順風）", "Health Care（順風）"]
    assert list(d["建議"]) == ["買進", "觀望", "買進"] and list(d["轉弱訊號"]) == ["0", "1", "2"]
    assert list(d["總分"]) == [91, 80, "—"]
    assert ("必要條件" in d.columns) is strict and ("硬性條件" in d.columns) is not strict
    assert ("籌碼峰支撐（參考）" in d.columns) is strict and ("停損參考" in d.columns) is not strict
    assert ("5 年平均 ROE（SEC）" in d.columns) is strict and ("ROE" in d.columns) is not strict


@pytest.mark.parametrize("strict", [False, True])
def test_empty_result_table(strict):
    """No stock qualifies: every column must still be produced (empty), without touching the
    numeric columns with string operations."""
    f, a = result_frame()
    d = display_frame(f.iloc[0:0], a, strict)
    expected = ["排名", "代碼", "公司", "產業", "建議", "轉弱訊號", "總分", "收盤價", "RSI"]
    assert all(c in d.columns for c in expected) and len(d) == 0


def test_arrow_backed_strings():
    f, a = result_frame()
    for col in ("name", "sector"):
        f[col] = f[col].astype("string[pyarrow]")
    a["advice"] = a["advice"].astype("string[pyarrow]")
    assert list(display_frame(f, a, True)["產業"]) == ["Tech（逆風）", "（順風）", "Health Care（順風）"]
    assert len(display_frame(f.iloc[0:0], a, True)) == 0
