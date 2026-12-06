"""PRC-xx: audit cached price data (prices.parquet) — coverage, missing days, bad values,
large jumps (corporate-action / data-error candidates), flat stretches, universe coverage."""
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from audit.common import CACHE, ensure_out, load_prices_wide, load_universe, split_ticker

JUMP_THRESHOLD = 0.20      # |daily return| above this is listed as a jump event
FLAT_STRETCH = 5           # consecutive unchanged closes this long look like a halt


def run(out: Path) -> dict:
    summary = {"checks": [], "notes": []}
    wide = load_prices_wide()
    if wide is None:
        summary["checks"].append(("prices.parquet 存在", "FAIL", "請先跑 app 或 run_audit --fresh"))
        return summary

    meta = json.loads((CACHE / "prices_meta.json").read_text()) if (CACHE / "prices_meta.json").exists() else {}
    summary["checks"].append(("快取日期", "INFO", str(meta.get("date", "?"))))

    rows, anomalies, jumps = [], [], []
    tickers = sorted(wide.columns.get_level_values(0).unique())
    for tk in tickers:
        df = split_ticker(wide, tk)
        if df.empty:
            continue
        idx = pd.DatetimeIndex(df.index)
        expected = pd.bdate_range(idx[0], idx[-1])
        missing = len(expected.difference(idx))
        bad_close = int((df["Close"] <= 0).sum() + df["Close"].isna().sum())
        zero_vol = int((df["Volume"] == 0).sum())
        ret = df["Close"].pct_change()
        jump = ret[ret.abs() > JUMP_THRESHOLD]
        for d, r in jump.items():
            vol_ratio = df["Volume"].loc[d] / df["Volume"].rolling(20).mean().loc[d]
            jumps.append({"ticker": tk, "date": str(pd.Timestamp(d).date()), "return": round(float(r), 4),
                          "volume_ratio": round(float(vol_ratio), 2) if pd.notna(vol_ratio) else None})
        flat_max = (df["Close"].diff() == 0).rolling(FLAT_STRETCH).sum().max()
        flat = bool(pd.notna(flat_max) and flat_max >= FLAT_STRETCH)
        if flat:
            anomalies.append({"ticker": tk, "issue": f"連續 {FLAT_STRETCH} 日以上收盤價完全不動（疑似停牌/資料卡住）"})
        if bad_close:
            anomalies.append({"ticker": tk, "issue": f"收盤價 <= 0 或缺失共 {bad_close} 筆"})
        if zero_vol:
            anomalies.append({"ticker": tk, "issue": f"成交量為 0 共 {zero_vol} 筆"})
        rows.append({"ticker": tk, "bars": len(df), "start": str(idx[0].date()), "end": str(idx[-1].date()),
                     "missing_bdays": missing, "bad_close": bad_close, "zero_volume": zero_vol})

    q = pd.DataFrame(rows)
    q.to_csv(out / "price_quality.csv", index=False)
    pd.DataFrame(jumps).to_csv(out / "jump_events.csv", index=False)
    pd.DataFrame(anomalies).to_csv(out / "price_anomalies.csv", index=False)

    # universe coverage: how many current constituents have prices?
    u = load_universe()
    if u is not None:
        have = set(q["ticker"])
        missing_tk = sorted(set(u["ticker"]) - have)
        coverage = len(have & set(u["ticker"])) / len(u)
        summary["checks"].append(("股票池價格覆蓋率 >= 95%", "PASS" if coverage >= 0.95 else "FAIL",
                                  f"{coverage:.1%}（缺 {len(missing_tk)} 檔: {missing_tk[:10]}）"))
    summary["checks"].append(("無收盤價 <= 0 或缺失", "PASS" if q["bad_close"].sum() == 0 else "FAIL",
                              f"共 {int(q['bad_close'].sum())} 筆"))
    summary["checks"].append(("單日漲跌 > 20% 事件", "INFO",
                              f"{len(jumps)} 筆（見 jump_events.csv，回測時應對照除權息/拆股日，見 corporate actions 稽核）"))
    summary["notes"].append(
        "prices.parquet 為 auto_adjust=True 的調整後價格：回測時會引入未來的拆股/股利調整資訊。"
        "回測前應改抓未調整價格並自行套用當時已知的公司事件（jump_events.csv 可作為事件清單的種子）。")
    return summary


if __name__ == "__main__":
    s = run(ensure_out())
    for c in s["checks"]:
        print(c)
    for n in s["notes"]:
        print("NOTE:", n)
