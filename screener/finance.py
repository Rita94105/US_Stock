"""財務體質分析（客戶文件第三節與七項財務門檻）。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .screen import CONDITION_BY_KEY, Thresholds

ROIC_MIN = 0.12  # 客戶門檻：ROIC ≥ 12%
OCF_TO_NI_MIN = 1.0  # 客戶門檻：營業現金流／淨利 ≥ 1.0
FCF_MARGIN_MIN = 0.15  # 客戶門檻：FCF 利潤率 > 15%
PCT_ROWS = {"營收成長率", "毛利率", "營業利益率", "純益率", "ROE", "ROIC", "FCF 利潤率", "資產負債率"}
MONEY_ROWS = {"營收（百萬美元）", "自由現金流（百萬美元）"}
YEARS_ROWS = {"總負債／自由現金流（年）"}


def _ok(x) -> bool:
    return x is not None and not pd.isna(x)


def format_value(metric: str, x) -> str:
    if not _ok(x):
        return "—"
    if metric in PCT_ROWS:
        return f"{x:.1%}"
    if metric in MONEY_ROWS:
        return f"{x:,.0f}"
    if metric in YEARS_ROWS:
        return f"{x:.1f} 年"
    return f"{x:.2f}"


def format_yearly(table: pd.DataFrame | None) -> pd.DataFrame | None:
    """Metric x fiscal-year table with formatted values (newest year first)."""
    if table is None or table.empty:
        return None
    years = [f"FY{str(c)[:7]}" for c in table.columns]
    out = pd.DataFrame([{**{"項目": metric}, **{y: format_value(metric, v) for y, v in zip(years, table.loc[metric])}}
                        for metric in table.index], columns=["項目"] + years)
    return out


def _latest(table: pd.DataFrame | None, metric: str) -> float:
    if table is None or metric not in table.index:
        return np.nan
    values = table.loc[metric].dropna()
    return float(values.iloc[0]) if len(values) else np.nan


def _average(table: pd.DataFrame | None, metric: str, years: int) -> tuple[float, int]:
    if table is None or metric not in table.index:
        return np.nan, 0
    values = table.loc[metric].dropna().head(years)
    return (float(values.mean()), len(values)) if len(values) else (np.nan, 0)


def _row(item: str, value: str, threshold: str, ok: bool | None, source: str) -> dict:
    return {"項目": item, "目前數值": value, "客戶門檻": threshold,
            "判斷": "—" if ok is None else ("✓ 通過" if ok else "✗ 未達"), "資料來源": source}


def fund_checklist(row: pd.Series, met: pd.DataFrame | None, ticker: str, t: Thresholds,
                   yearly: pd.DataFrame | None) -> pd.DataFrame:
    """The client's financial thresholds for one stock, with the value, threshold and verdict of each."""
    # on a fresh installation the fundamentals are not downloaded yet: add the expected columns as missing values
    needed = ["roe", "eps_growth", "peg", "trailing_eps", "debt_to_fcf", "debt_to_equity", "gross_margin",
              "operating_margin", "profit_margin", "trailing_pe", "forward_pe", "price_to_book", "ev_to_ebitda"]
    row = row.reindex(list(row.index) + [c for c in needed if c not in row.index])
    rows = []

    # 1. ROE：客戶要求 5 年平均
    avg, n = _average(yearly, "ROE", 5)
    if _ok(avg):
        rows.append(_row("股東權益報酬率 (ROE)", f"{avg:.1%}（{n} 年平均）", f"5 年平均 ≥ {t.roe_min:.0f}%", avg >= t.roe_min / 100, "年度財報"))
    elif _ok(row.get("roe")):
        rows.append(_row("股東權益報酬率 (ROE)", f"{row['roe']:.1%}（近四季）", f"5 年平均 ≥ {t.roe_min:.0f}%", None, "近四季資料，非 5 年平均"))
    else:
        rows.append(_row("股東權益報酬率 (ROE)", "—", f"5 年平均 ≥ {t.roe_min:.0f}%", None, "資料不足"))

    # 2. ROIC
    avg, n = _average(yearly, "ROIC", 5)
    if _ok(avg):
        rows.append(_row("投入資本報酬率 (ROIC)", f"{avg:.1%}（{n} 年平均）", f"≥ {ROIC_MIN:.0%}", avg >= ROIC_MIN, "年度財報"))
    else:
        rows.append(_row("投入資本報酬率 (ROIC)", "—", f"≥ {ROIC_MIN:.0%}", None, "資料不足"))

    # 3–4. 成長率與 PEG：來自篩選條件（Yahoo 分析師預估）
    for key, item, threshold in (("growth_range", "預估 EPS 成長率", CONDITION_BY_KEY["growth_range"].label),
                                 ("peg_max", "PEG（本益比／成長率）", f"≤ {t.peg_max}（EPS 基期 ≥ {t.eps_base:.0f} 美元）")):
        cond = CONDITION_BY_KEY[key]
        value = cond.value(row, t)
        ok = bool(met.loc[ticker, key]) if met is not None and key in met.columns else None
        source = "Yahoo 分析師預估" if not value.startswith("—") else "資料不足"
        rows.append(_row(item, value, threshold, ok, source))

    # 5–8. 負債與現金流：優先用年度財報
    spec = (
        ("debt_fcf", "總負債／自由現金流", "總負債／自由現金流（年）", f"≤ {t.debt_to_fcf_max:.0f} 年", lambda v: v <= t.debt_to_fcf_max),
        ("debt_equity", "負債權益比 (D/E)", "負債權益比 (D/E)", f"≤ {t.debt_to_equity_max:.1f}", lambda v: v <= t.debt_to_equity_max),
    )
    for key, item, metric, threshold, test in spec:
        value = _latest(yearly, metric)
        if _ok(value):
            rows.append(_row(item, format_value(metric, value), threshold, test(value), "年度財報（最近年度）"))
        else:
            cond = CONDITION_BY_KEY[key]
            text = cond.value(row, t)
            rows.append(_row(item, text, threshold, bool(met.loc[ticker, key]) if met is not None and key in met.columns else None,
                             "Yahoo 近四季" if not text.startswith("—") else "資料不足"))

    ocf_ni = _latest(yearly, "營業現金流／淨利")
    rows.append(_row("營業現金流／淨利", format_value("x", ocf_ni), f"≥ {OCF_TO_NI_MIN:.1f}",
                     ocf_ni >= OCF_TO_NI_MIN if _ok(ocf_ni) else None, "年度財報（最近年度）" if _ok(ocf_ni) else "資料不足"))
    fcf_margin = _latest(yearly, "FCF 利潤率")
    rows.append(_row("自由現金流利潤率", format_value("FCF 利潤率", fcf_margin), f"> {FCF_MARGIN_MIN:.0%}",
                     fcf_margin > FCF_MARGIN_MIN if _ok(fcf_margin) else None, "年度財報（最近年度）" if _ok(fcf_margin) else "資料不足"))

    # 9. 三大利潤率（近四季）
    margins = [row.get(k) for k in ("gross_margin", "operating_margin", "profit_margin")]
    text = "／".join(f"{m:.1%}" if _ok(m) else "—" for m in margins)
    rows.append(_row("三大利潤率（毛利／營業／純益，近四季）", text, "趨勢向上（見年度趨勢表）", None, "Yahoo 近四季"))

    # 10. 其他安全性指標（客戶未設門檻）
    for metric, item, note in (("利息保障倍數", "利息保障倍數", "越高越安全"), ("淨負債／EBITDA", "淨負債／EBITDA", "越低越安全")):
        value = _latest(yearly, metric)
        rows.append(_row(item, format_value(metric, value), f"{note}（客戶未設門檻）", None,
                         "年度財報（最近年度）" if _ok(value) else "資料不足"))

    # 11. 估值
    parts = [f"{label} {row[k]:.1f}" for label, k in (("本益比", "trailing_pe"), ("預估本益比", "forward_pe"),
                                                       ("股價淨值比", "price_to_book"), ("EV/EBITDA", "ev_to_ebitda")) if _ok(row.get(k))]
    rows.append(_row("估值（相對估值）", "／".join(parts) or "—", "PEG ≤ 0.8", None, "Yahoo"))
    return pd.DataFrame(rows)
