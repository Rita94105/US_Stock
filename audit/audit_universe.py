"""UNI-xx: audit the S&P 500 universe file (and optionally diff against the live Wikipedia list).

Historical constituents (to avoid survivorship bias in backtests) are NOT derivable from the
current list. Set env SP500_HISTORY_URL to a CSV with columns ticker,from,to (e.g. a Sharadar /
Norgate export, or a table rebuilt from Wikipedia's page history via the Wayback Machine);
the script then validates and copies it into the output folder.
"""
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from audit.common import CACHE, ensure_out, load_universe


def run(out: Path) -> dict:
    summary = {"checks": [], "notes": []}
    u = load_universe()
    if u is None:
        summary["checks"].append(("universe.csv 存在", "FAIL", "檔案不存在，請先跑 app 或 run_audit --fresh"))
        return summary

    ok_cols = list(u.columns) == ["ticker", "name", "sector"]
    summary["checks"].append(("欄位為 ticker/name/sector", "PASS" if ok_cols else "FAIL", str(u.columns.tolist())))
    dups = u["ticker"].duplicated().sum()
    summary["checks"].append(("無重複 ticker", "PASS" if dups == 0 else "FAIL", f"重複 {dups} 筆"))
    bad_fmt = u["ticker"].str.contains(r"\.", regex=True).sum()
    summary["checks"].append(("ticker 無 '.' (已轉成 '-')", "PASS" if bad_fmt == 0 else "FAIL", f"{bad_fmt} 筆"))
    summary["checks"].append(("成分股數量", "INFO", f"{len(u)} 檔"))
    u.to_csv(out / "universe_checked.csv", index=False)

    # optional: diff against the live Wikipedia list (needs network; failure is non-fatal)
    try:
        import io
        import requests
        from screener.data import UNIVERSE_URL
        resp = requests.get(UNIVERSE_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=20)
        resp.raise_for_status()
        live = pd.read_html(io.StringIO(resp.text))[0]
        live_tickers = set(live["Symbol"].str.replace(".", "-", regex=False))
        cached = set(u["ticker"])
        summary["checks"].append(("與 live Wikipedia 清單一致",
                                  "PASS" if live_tickers == cached else "WARN",
                                  f"只在 live: {sorted(live_tickers - cached)[:10]}, 只在 cache: {sorted(cached - live_tickers)[:10]}"))
    except Exception as exc:
        summary["notes"].append(f"無法連線比對 live 清單（非致命）：{exc}")

    # historical constituents for backtests
    url = os.environ.get("SP500_HISTORY_URL")
    if url:
        try:
            hist = pd.read_csv(url)
            assert {"ticker", "from", "to"} <= set(hist.columns)
            hist.to_csv(out / "sp500_history.csv", index=False)
            summary["checks"].append(("歷史成分股表 (SP500_HISTORY_URL)", "PASS", f"{len(hist)} 筆"))
        except Exception as exc:
            summary["checks"].append(("歷史成分股表 (SP500_HISTORY_URL)", "FAIL", str(exc)))
    else:
        summary["notes"].append(
            "歷史成分股表尚未提供：回測前請設定環境變數 SP500_HISTORY_URL 指向含 ticker/from/to 欄位的 CSV"
            "（可用 Sharadar/Norgate 付費資料，或自行從 Wikipedia 各年度存檔經 Wayback Machine 重建），"
            "否則回測會有 survivorship bias。")
    return summary


if __name__ == "__main__":
    out = ensure_out()
    s = run(out)
    for c in s["checks"]:
        print(c)
    for n in s["notes"]:
        print("NOTE:", n)
