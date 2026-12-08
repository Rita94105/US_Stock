"""Point-in-time fundamentals from SEC EDGAR XBRL ("companyfacts").

Every reported number carries the date it was *filed*. A value is treated as known from its
filing date onward, and only filings made on or before the as-of date are used, so a backtest
never sees a number before the market could see it. Later restatements replace the original
value only from their own (later) filing date.

Metrics follow the client's thresholds (document section 4-1):
  ROE        5-year average of net income / average stockholders' equity (>= 3 annual periods required)
  ROIC       after-tax operating income / invested capital, latest fiscal year, where
             invested capital = total assets - cash (i.e. total liabilities + equity - cash)
  Debt / FCF total debt / free cash flow, latest fiscal year (debt = long-term debt + current debt,
             FCF = operating cash flow - capital expenditure)
  D/E        total debt / stockholders' equity, latest fiscal year
  OCF / NI   operating cash flow / net income, latest fiscal year
Expected profit growth (G) and PEG need analyst estimates, which have no free point-in-time
history; they are intentionally NOT part of this module.
"""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"
FACTS_FILE = CACHE_DIR / "sec_facts.parquet"
STEPS_FILE = CACHE_DIR / "sec_fundamental_steps.parquet"
SEC_URL = "https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json"
USER_AGENT = "stock-screener-validation research@example.com"

# (canonical name, list of us-gaap tags to try in order, kind)
TAGS = [
    ("net_income", ["NetIncomeLoss"], "duration"),
    ("equity", ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"], "instant"),
    ("assets", ["Assets"], "instant"),
    ("cash", ["CashAndCashEquivalentsAtCarryingValue", "Cash"], "instant"),
    ("ocf", ["NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInOperatingActivitiesContinuingOperations"], "duration"),
    ("capex", ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"], "duration"),
    ("op_income", ["OperatingIncomeLoss"], "duration"),
    ("tax", ["IncomeTaxExpenseBenefit"], "duration"),
    ("pretax", ["IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest",
                "IncomeLossFromContinuingOperationsBeforeIncomeTaxesMinorityInterestAndIncomeLossFromEquityMethodInvestments",
                "PretaxIncomeLoss", "IncomeLossFromContinuingOperationsBeforeIncomeTaxes"], "duration"),
    ("debt_lt", ["LongTermDebtNoncurrent", "LongTermDebt", "LongTermDebtAndCapitalLeaseObligations"], "instant"),
    ("debt_st", ["DebtCurrent", "LongTermDebtCurrent"], "instant"),
]

THRESHOLDS = {"roe_min": 0.15, "roic_min": 0.12, "debt_fcf_max": 3.0, "de_max": 0.5, "ocf_ni_min": 1.0}
METRICS = ["roe", "roic", "debt_fcf", "de", "ocf_ni"]


# --------------------------------------------------------------------------- download
def _is_annual(row: dict, kind: str) -> bool:
    if row.get("form") != "10-K" or row.get("fp") != "FY":
        return False
    if kind == "instant":
        return True
    start, end = pd.Timestamp(row["start"]), pd.Timestamp(row["end"])
    return 340 <= (end - start).days <= 390


def _json_body(r) -> dict:
    """Parse a response as JSON, raising a descriptive error on empty/HTML bodies (SEC's edge
    sometimes returns 200 + an HTML block page), instead of a bare JSONDecodeError."""
    try:
        return r.json()
    except ValueError as exc:
        headers = getattr(r, "headers", None) or {}
        snippet = (getattr(r, "text", "") or "")[:120]
        raise ValueError(f"回應不是 JSON（status {r.status_code}, content-type "
                         f"{headers.get('Content-Type', '?')}）: {snippet!r}") from exc


def fetch_company_facts(cik: int, session: requests.Session | None = None) -> list[dict]:
    """Annual (10-K) observations of the needed tags for one company: one row per (tag, period, filing)."""
    s = session or requests.Session()
    for attempt in range(4):
        try:
            r = s.get(SEC_URL.format(cik=cik),
                      headers={"User-Agent": USER_AGENT, "Accept": "application/json"}, timeout=90)
            if r.status_code == 404:
                return []
            if r.status_code == 429:  # SEC fair-access rate limit
                time.sleep(float((getattr(r, "headers", None) or {}).get("Retry-After", 10)))
                continue
            r.raise_for_status()
            facts = _json_body(r).get("facts", {}).get("us-gaap", {})
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))
    out = []
    for name, tags, kind in TAGS:
        for tag in tags:
            concept = facts.get(tag)
            if not concept:
                continue
            for unit, rows in concept["units"].items():
                if unit != "USD":
                    continue
                for row in rows:
                    if _is_annual(row, kind):
                        out.append({"cik": cik, "metric": name, "tag": tag, "end": row["end"], "val": float(row["val"]),
                                    "filed": row["filed"], "fy": row.get("fy")})
            if out and any(o["metric"] == name for o in out):
                break  # first tag that yields data for this metric wins
    return out


def download_sec_funds(hist: pd.DataFrame, force: bool = False, max_workers: int = 4, progress=None) -> pd.DataFrame:
    """Download and cache the annual facts of every company in `hist` that has a CIK.
    `progress` (optional) is a streamlit-like bar: progress.progress(0-100, text=...)."""
    if FACTS_FILE.exists() and not force:
        old = pd.read_parquet(FACTS_FILE)
        missing = set(hist["cik"].dropna().astype(int)) - set(old["cik"].unique())
        if not missing:
            return old
    else:
        old = pd.DataFrame()
    done = set(old["cik"].unique()) if len(old) else set()
    todo = sorted(set(hist["cik"].dropna().astype(int)) - done)
    print(f"[sec] downloading company facts for {len(todo)} companies", flush=True)
    lock, rows, failed = threading.Lock(), [], []
    local = threading.local()

    def one(cik):
        if not hasattr(local, "s"):
            local.s = requests.Session()
        try:
            facts = fetch_company_facts(cik, local.s)
        except Exception as exc:
            with lock:
                failed.append((cik, str(exc)[:80]))
            facts = []
        time.sleep(0.12)  # stay well inside the SEC's 10 requests/second limit
        with lock:
            rows.extend(facts)

    with ThreadPoolExecutor(max_workers) as pool:
        for i, _ in enumerate(pool.map(one, todo)):
            if (i + 1) % 50 == 0:
                print(f"  [sec] {i + 1}/{len(todo)}", flush=True)
            if progress is not None and todo and ((i + 1) % 10 == 0 or i + 1 == len(todo)):
                progress.progress(min(100 * (i + 1) // len(todo), 100), text=f"SEC 財報：{i + 1}/{len(todo)} 檔公司")
    if progress is not None:
        progress.progress(100, text="SEC 財報下載完成")
    new = pd.DataFrame(rows)
    if len(new):
        new["end"], new["filed"] = pd.to_datetime(new["end"]), pd.to_datetime(new["filed"])
    allf = pd.concat([old, new], ignore_index=True) if len(old) else new
    allf.to_parquet(FACTS_FILE)
    print(f"[sec] {len(allf)} observations for {allf['cik'].nunique() if len(allf) else 0} companies; "
          f"{len(failed)} failed{(': ' + str(failed[:5])) if failed else ''}", flush=True)
    return allf


# --------------------------------------------------------------------------- point-in-time metrics
def _latest_by_period(g: pd.DataFrame) -> pd.Series:
    """period end -> value of the latest filing (as known at the state's filing date)."""
    return g.sort_values("filed").drop_duplicates("end", keep="last").set_index("end")["val"]


def _state_metrics(state: pd.DataFrame) -> dict:
    """Metrics from everything filed so far (one 'state'). Each series is indexed by the fiscal
    period end, newest first, holding the latest filed value for that period."""
    v = {m: _latest_by_period(g).sort_index(ascending=False) for m, g in state.groupby("metric")}
    out = dict.fromkeys(METRICS, np.nan)

    def latest(s):
        return float(s.iloc[0]) if s is not None and len(s) else np.nan

    ni, eq = v.get("net_income"), v.get("equity")
    if ni is None or eq is None or not len(ni):
        return out
    ends = ni.index[:5]                                          # latest five fiscal-year ends
    roe = []
    for e in ends:
        prior = eq.index[eq.index < e - pd.Timedelta(days=300)]
        if e in eq.index and len(prior) and eq[e] + eq[prior[0]] > 0:
            roe.append(ni[e] / ((eq[e] + eq[prior[0]]) / 2))
    if len(roe) >= 3:                                            # "5-year average"; younger companies need >= 3 years
        out["roe"] = float(np.mean(roe))
    last = ends[0]
    ic = latest(v.get("assets")) - latest(v.get("cash"))        # total liabilities + equity - cash
    op, tax, pre = latest(v.get("op_income")), latest(v.get("tax")), latest(v.get("pretax"))
    if np.isfinite(ic) and ic > 0 and np.isfinite(op):
        rate = 0.21                                              # default statutory rate when the reported rate is unusable
        if np.isfinite(tax) and np.isfinite(pre) and pre > 0:
            rate = float(np.clip(tax / pre, 0.0, 0.5))
        out["roic"] = op * (1 - rate) / ic
    debt_lt, debt_st = latest(v.get("debt_lt")), latest(v.get("debt_st"))
    debt = debt_lt + (debt_st if np.isfinite(debt_st) else 0.0)
    ocf, capex = latest(v.get("ocf")), latest(v.get("capex"))
    fcf = ocf - abs(capex) if np.isfinite(ocf) and np.isfinite(capex) else np.nan
    if np.isfinite(debt) and np.isfinite(fcf) and fcf > 0:
        out["debt_fcf"] = debt / fcf
    if np.isfinite(debt) and last in eq.index and eq[last] > 0:
        out["de"] = debt / eq[last]
    if np.isfinite(ocf) and ni[last] > 0:
        out["ocf_ni"] = ocf / ni[last]
    return out


def build_fundamental_steps(facts: pd.DataFrame, tickers_with_cik: pd.Series) -> pd.DataFrame:
    """One row per (ticker, filing date): the metrics as known right after that filing.
    `tickers_with_cik`: Series ticker -> cik."""
    rows = []
    inv = {int(c): tk for tk, c in tickers_with_cik.items()}
    for cik, g in facts.groupby("cik"):
        tk = inv.get(int(cik))
        if tk is None:
            continue
        g = g.sort_values("filed")
        for filed, state in g.groupby("filed", sort=True):
            everything = g[g["filed"] <= filed]
            m = _state_metrics(everything)
            rows.append({"ticker": tk, "filed": filed, **m})
    steps = pd.DataFrame(rows)
    if len(steps):
        for k, v in THRESHOLDS.items():
            metric = {"roe_min": "roe", "roic_min": "roic", "debt_fcf_max": "debt_fcf", "de_max": "de",
                      "ocf_ni_min": "ocf_ni"}[k]
            steps[k] = steps[metric] >= v if k.endswith("_min") else steps[metric] <= v
        steps["n_pass"] = steps[[c for c in THRESHOLDS]].sum(axis=1)
        steps = steps.sort_values(["ticker", "filed"])
    return steps


def make_fund_pass_fn(steps: pd.DataFrame):
    """fund_pass_fn(d) -> set of tickers meeting all five point-in-time thresholds on date d."""
    groups = {tk: g.set_index("filed") for tk, g in steps.groupby("ticker")} if len(steps) else {}

    def fn(d):
        d = pd.Timestamp(d)
        out = set()
        for tk, g in groups.items():
            i = g.index.searchsorted(d, side="right") - 1
            if i >= 0 and bool(g.iloc[i]["n_pass"] == len(THRESHOLDS)):
                out.add(tk)
        return out
    return fn


def latest_fund_state(steps: pd.DataFrame, as_of) -> pd.DataFrame:
    """Per-ticker metrics and threshold flags as known on `as_of` (index = ticker)."""
    rows = []
    for tk, g in steps.sort_values("filed").groupby("ticker"):
        upto = g[g["filed"] <= pd.Timestamp(as_of)]
        if len(upto):
            rows.append({"ticker": tk, **upto.iloc[-1].to_dict()})
    out = pd.DataFrame(rows).set_index("ticker")
    return out[list(THRESHOLDS) + METRICS] if len(out) else out


def ensure_fund_steps(hist: pd.DataFrame, progress=None) -> pd.DataFrame:
    """Build (download if needed) the cached point-in-time fundamental table."""
    if STEPS_FILE.exists():
        return pd.read_parquet(STEPS_FILE)
    facts = download_sec_funds(hist, force=False, progress=progress)
    ciks = hist.dropna(subset=["cik"]).set_index("ticker")["cik"]
    steps = build_fundamental_steps(facts, ciks)
    STEPS_FILE.parent.mkdir(exist_ok=True)
    steps.to_parquet(STEPS_FILE)
    if progress is not None:
        progress.progress(100, text="SEC 財務門檻整理完成")
    return steps
