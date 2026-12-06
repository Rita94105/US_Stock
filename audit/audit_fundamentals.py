"""FUN-xx: audit cached fundamentals (fundamentals.parquet) — NaN rates of the fields the
screener actually uses, derived-column health (eps_growth / PEG / debt_to_fcf), outliers."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from audit.common import CACHE, ensure_out

# fields consumed by screener/screen.py + app.py
USED = ["roe", "return_on_capital", "eps_growth", "peg", "trailing_eps", "debt_to_fcf",
        "debt_to_equity", "forward_pe", "trailing_pe", "gross_margin", "operating_margin",
        "profit_margin", "revenue_growth", "price_to_book", "ev_to_ebitda"]


def run(out: Path) -> dict:
    summary = {"checks": [], "notes": []}
    f = CACHE / "fundamentals.parquet"
    if not f.exists():
        summary["checks"].append(("fundamentals.parquet 存在", "FAIL", "請先在 app 下載財務數據，或 run_audit --fresh"))
        return summary
    fund = pd.read_parquet(f)
    meta = json.loads((CACHE / "fundamentals_meta.json").read_text()) if (CACHE / "fundamentals_meta.json").exists() else {}
    summary["checks"].append(("快取日期 / 版本", "INFO", f"{meta.get('date', '?')} v{meta.get('version', '?')}, {len(fund)} 檔"))

    nan_rows = []
    for col in USED:
        if col not in fund.columns:
            nan_rows.append({"欄位": col, "NaN 比例": 1.0, "備註": "欄位不存在"})
            continue
        nan_rows.append({"欄位": col, "NaN 比例": round(float(fund[col].isna().mean()), 4),
                         "備註": "影響篩選條件" if col in ("roe", "eps_growth", "peg", "debt_to_fcf", "debt_to_equity") else ""})
    nan = pd.DataFrame(nan_rows)
    nan.to_csv(out / "fundamentals_nan_rates.csv", index=False)
    for col in ("roe", "eps_growth", "peg", "debt_to_fcf", "debt_to_equity", "forward_pe", "free_cashflow"):
        if col in fund.columns:
            rate = float(fund[col].isna().mean())
            summary["checks"].append((f"{col} 缺失率 < 30%", "PASS" if rate < 0.30 else "FAIL", f"{rate:.1%}"))

    outliers = []
    def flag(col, cond, desc):
        if col in fund.columns:
            bad = fund[cond(fund[col])]
            for tk, v in bad[col].items():
                outliers.append({"ticker": tk, "欄位": col, "數值": v, "問題": desc})
    flag("roe", lambda s: s.abs() > 5, "ROE 超過 ±500%")
    flag("peg", lambda s: s < 0, "PEG < 0")
    flag("debt_to_equity", lambda s: s > 10, "D/E > 10")
    flag("forward_pe", lambda s: s < 0, "預估本益比 < 0")
    flag("eps_growth", lambda s: s.abs() > 500, "預估成長率超過 ±500%")
    pd.DataFrame(outliers).to_csv(out / "fundamentals_outliers.csv", index=False)
    summary["checks"].append(("異常值筆數", "INFO", f"{len(outliers)} 筆（見 fundamentals_outliers.csv）"))

    stmt_dir = CACHE / "statements"
    n_stmt = len(list(stmt_dir.glob("*.csv"))) if stmt_dir.exists() else 0
    summary["checks"].append(("年度財報快取檔數", "INFO", f"{n_stmt} 檔（抽樣對 SEC EDGAR 比對需另行加網路稽核）"))
    summary["notes"].append(
        "財務欄位為 Yahoo 近四季近似值：ROE 非客戶要求的 5 年平均，PEG/成長率用分析師預估 EPS 推算。"
        "回測時這部分的資料品質誤差會直接影響財務條件，建議抽樣 10 檔對 SEC EDGAR XBRL 比對。")
    return summary


if __name__ == "__main__":
    s = run(ensure_out())
    for c in s["checks"]:
        print(c)
    for n in s["notes"]:
        print("NOTE:", n)
