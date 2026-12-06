"""Run all data audits and write audit/output/audit_report.md.

Usage:
    python audit/run_audit.py              # audit the current .cache/ (read-only)
    python audit/run_audit.py --fresh      # re-download everything first (needs network,
                                           # ~5-10 min for prices + fundamentals), then audit

Recommended flow before backtesting:
    1. mv .cache .cache.bak                # keep the old cache for drift comparison
    2. python audit/run_audit.py --fresh    # clean download + audit
    3. read audit/output/audit_report.md
"""
import argparse
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from audit import audit_fundamentals, audit_macro, audit_prices, audit_universe
from audit.common import ensure_out


def fresh_download():
    from screener.data import load_fundamentals, load_prices, load_universe
    from screener.market import load_macro, load_vix
    print("[fresh] 下載股票池…")
    universe = load_universe(force=True)
    tickers = universe["ticker"].tolist()
    print(f"[fresh] 下載 {len(tickers)} 檔價格（約 1-2 分鐘）…")
    prices = load_prices(tickers, force=True)
    print(f"[fresh] 成功 {len(prices)} 檔；下載財務數據（約 3-5 分鐘）…")
    load_fundamentals(tickers, force=True)
    print("[fresh] 下載 FRED / VIX…")
    load_macro(force=True)
    load_vix(force=True)
    print("[fresh] 完成。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fresh", action="store_true", help="重新下載全部資料再稽核（約 5-10 分鐘，需要網路）")
    args = ap.parse_args()

    if args.fresh:
        fresh_download()

    out = ensure_out()
    sections = {
        "股票池 (UNI)": audit_universe.run(out),
        "價格資料 (PRC)": audit_prices.run(out),
        "財務資料 (FUN)": audit_fundamentals.run(out),
        "總體經濟資料 (MAC)": audit_macro.run(out),
    }

    lines = [f"# 資料稽核報告 audit_report", f"",
             f"- 日期：{date.today().isoformat()}",
             f"- 稽核對象：`.cache/`（唯讀）",
             f"- 明細 CSV：`audit/output/`",
             ""]
    n_fail = 0
    for name, s in sections.items():
        lines += [f"## {name}", ""]
        for label, status, detail in s["checks"]:
            if status == "FAIL":
                n_fail += 1
            lines.append(f"- [{status}] {label} — {detail}")
        for note in s["notes"]:
            lines.append(f"- NOTE：{note}")
        lines.append("")
    lines += ["## 結論", "",
              f"- FAIL 項目數：{n_fail}",
              "- 回測前置條件：所有 FAIL 項都必須有處理規則（剔除 / 補值 / 標記 / 改資料源），"
              "並記錄在此報告；歷史成分股表（sp500_history.csv）與公司事件清單（jump_events.csv）必須就緒。",
              ""]
    report = out / "audit_report.md"
    report.write_text("\n".join(lines))
    print(f"報告已寫入 {report}（FAIL {n_fail} 項）")
    for name, s in sections.items():
        print(f"\n== {name} ==")
        for label, status, detail in s["checks"]:
            print(f"  [{status}] {label} — {detail}")


if __name__ == "__main__":
    main()
