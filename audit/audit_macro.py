"""MAC-xx: audit cached FRED series and VIX — staleness, gaps, 10Y/2Y alignment."""
import sys
from datetime import date
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from audit.common import CACHE, ensure_out

def max_stale_days(s: pd.Series) -> int:
    """Freshness budget by frequency: daily ~10d, weekly ~14d, monthly ~75d (CPI/工業生產
    的發布落後約 5-6 週屬正常，例如 12/5 時最新觀測仍是 10/1）。"""
    if len(s) < 2:
        return 10
    gap = float(s.index.to_series().diff().dt.days.median())
    if gap >= 25:
        return 75
    if gap >= 6:
        return 14
    return 10


def run(out: Path) -> dict:
    summary = {"checks": [], "notes": []}
    fred_dir = CACHE / "fred"
    rows = []
    series = {}
    if fred_dir.exists():
        for f in sorted(fred_dir.glob("*.csv")):
            df = pd.read_csv(f, parse_dates=["observation_date"]).set_index("observation_date")
            col = df.columns[0]
            s = pd.to_numeric(df[col], errors="coerce").dropna()
            series[f.stem] = s
            last = s.index[-1].date() if len(s) else None
            stale = (date.today() - last).days if last else None
            budget = max_stale_days(s)
            rows.append({"series": f.stem, "obs": len(s), "last": str(last), "stale_days": stale,
                         "freshness_budget_days": budget,
                         "nan_ratio": round(float(pd.to_numeric(df[col], errors="coerce").isna().mean()), 4)})
    q = pd.DataFrame(rows)
    q.to_csv(out / "macro_quality.csv", index=False)
    for r in rows:
        budget = r["freshness_budget_days"]
        ok = r["stale_days"] is not None and r["stale_days"] <= budget
        summary["checks"].append((f"{r['series']} 資料新鮮（預算 {budget} 天）",
                                  "PASS" if ok else "FAIL",
                                  f"最後觀測 {r['last']}，距今 {r['stale_days']} 天"))

    if "DGS10" in series and "DGS2" in series:
        aligned = series["DGS10"].index.intersection(series["DGS2"].index)
        both = len(aligned)
        summary["checks"].append(("DGS10/DGS2 同日對齊筆數", "INFO", f"{both} 天可計算殖利率曲線"))

    vix_f = CACHE / "vix.parquet"
    if vix_f.exists():
        v = pd.read_parquet(vix_f)["Close"].dropna()
        last = v.index[-1].date()
        summary["checks"].append(("VIX 資料新鮮（預算 10 天）",
                                  "PASS" if (date.today() - last).days <= 10 else "FAIL",
                                  f"最後 {last}，值 {float(v.iloc[-1]):.1f}"))
    else:
        summary["checks"].append(("vix.parquet 存在", "FAIL", "請先跑 app 或 run_audit --fresh"))

    summary["notes"].append(
        "FRED 資料會事後修訂（revisions）：回測時理想上應使用當時發布值。免費稽核只能記錄此限制，"
        "若要消除，需使用有歷史版本的付費資料源。")
    return summary


if __name__ == "__main__":
    s = run(ensure_out())
    for c in s["checks"]:
        print(c)
    for n in s["notes"]:
        print("NOTE:", n)
