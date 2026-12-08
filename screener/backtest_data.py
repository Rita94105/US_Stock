"""Point-in-time data for backtesting. Closes the two data gaps from VALIDATION_PLAN.md:

1. Historical S&P 500 constituents (survivorship bias): rebuilt from Wayback Machine snapshots
   of the Wikipedia "List of S&P 500 companies" page (option A), or loaded from a CSV pointed
   to by the SP500_HISTORY_URL env var (e.g. a paid Sharadar export with columns ticker,from,to).

2. Unadjusted prices + corporate actions: raw prices are downloaded with auto_adjust=False and
   actions=True; the adjustment factor C(t) only accumulates events with date <= t, so the
   adjusted series adjusted(t) = raw(t) * C(t) is point-in-time safe (no future information),
   unlike yfinance's auto_adjust=True which retro-adjusts all history with today's factors.
"""
from __future__ import annotations

import io
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"
WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
ARCHIVE = "https://web.archive.org"
OHLCV = ["Open", "High", "Low", "Close", "Volume"]
BENCHMARK = "SPY"


def _norm_ticker(s) -> str:
    return str(s).replace(".", "-")


# --------------------------------------------------------------------------- 1. historical constituents
def _read_json_file(path: Path):
    """json.loads of a cache file; None when missing, empty, or corrupt (e.g. an interrupted
    write leaves a 0-byte file, whose json.loads fails with "Expecting value: line 1 column 1")."""
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _cdx_snapshots(from_year: int = 2015, to_year: int | None = None, every_months: int = 6) -> list[str]:
    """Wayback CDX timestamps (YYYYMMDDhhmmss) of successful captures, thinned to ~every N months.

    archive.org sometimes answers 200 with an empty or HTML body (throttling/maintenance); that
    is retried, and only after all attempts fails with a clear error instead of a bare
    JSONDecodeError ("Expecting value: line 1 column 1 (char 0)")."""
    to_year = to_year or pd.Timestamp.today().year
    url = (f"{ARCHIVE}/cdx/search/cdx?url=en.wikipedia.org/wiki/List_of_S%26P_500_companies"
           f"&output=json&from={from_year}&to={to_year}&filter=statuscode:200&collapse=timestamp:6")
    last_exc: Exception | None = None
    for attempt in range(4):
        try:
            resp = requests.get(url, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
            resp.raise_for_status()
            rows = resp.json()[1:]  # empty/HTML body raises JSONDecodeError -> retried below
            picked, last = [], None
            for r in rows:
                d = pd.to_datetime(r[1], format="%Y%m%d%H%M%S")
                if last is None or (d.year - last.year) * 12 + (d.month - last.month) >= every_months:
                    picked.append(r[1])
                    last = d
            return picked
        except Exception as exc:  # HTTP errors AND non-JSON/empty bodies (JSONDecodeError)
            last_exc = exc
            if attempt < 3:
                time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Wayback CDX 查詢失敗（可能被限流或維護中）：{last_exc}")


def _parse_universe_html(text: str) -> pd.DataFrame | None:
    """Wikipedia table -> ticker/name/sector. Older captures use 'Ticker symbol'/'Company'."""
    aliases = {"ticker": ["Symbol", "Ticker symbol", "Ticker Symbol"], "name": ["Security", "Company"],
               "sector": ["GICS Sector"], "cik": ["CIK"]}
    for tb in pd.read_html(io.StringIO(text)):
        cols = [str(c) for c in tb.columns]
        found = {}
        for canon, names in aliases.items():
            for n in names:
                if n in cols:
                    found[canon] = n
                    break
        if "ticker" in found:
            u = tb[list(found.values())].copy()
            u.columns = list(found.keys())  # positional rename: safe even with duplicate headers
            for col in ("name", "sector", "cik"):
                if col not in u.columns:
                    u[col] = None
            u = u[["ticker", "name", "sector", "cik"]]
            u["ticker"] = u["ticker"].map(_norm_ticker)
            u["cik"] = pd.to_numeric(u["cik"], errors="coerce")
            return u
    return None


def _fetch_snapshot(ts: str):
    """Fetch one Wayback snapshot (id_ = original HTML, no rewrite). Returns (date, universe)."""
    url = f"{ARCHIVE}/web/{ts}id_/{WIKI_URL}"
    for attempt in range(3):
        try:
            r = requests.get(url, timeout=90, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code == 200:
                u = _parse_universe_html(r.text)
                if u is not None:
                    return pd.to_datetime(ts, format="%Y%m%d%H%M%S").normalize(), u
        except Exception:
            pass
        time.sleep(2 * (attempt + 1))
    return None, None


def fetch_sp500_history(from_year: int = 2019, every_months: int = 3, force: bool = False) -> pd.DataFrame:
    """Historical S&P 500 membership as ticker,from,to,sector (from/to = first/last snapshot
    containing the ticker; the live list is always the final snapshot; sector = the most recent
    one seen). Cached in .cache/sp500_history.csv.
    SP500_HISTORY_URL (CSV with ticker,from,to) overrides the Wayback rebuild."""
    f = CACHE_DIR / "sp500_history.csv"
    env = os.environ.get("SP500_HISTORY_URL")
    if env and not force:
        print(f"[sp500_history] loading from SP500_HISTORY_URL={env}")
        return pd.read_csv(env, parse_dates=["from", "to"])
    if f.exists() and not force:
        hist = pd.read_csv(f, parse_dates=["from", "to"])
        cadence = (_read_json_file(CACHE_DIR / "sp500_history_meta.json") or {}).get("every_months")
        if cadence == every_months:
            return hist
        print(f"[sp500_history] cache cadence ({cadence} months) != requested ({every_months}); rebuilding")

    CACHE_DIR.mkdir(exist_ok=True)
    members: list[tuple[pd.Timestamp, set[str]]] = []
    sectors: dict[str, str] = {}
    ciks: dict[str, int] = {}
    for ts in _cdx_snapshots(from_year, every_months=every_months):
        d, u = _fetch_snapshot(ts)
        if u is not None:
            tickers_seen = set(u["ticker"])
            members.append((d, tickers_seen))
            if "sector" in u.columns:
                sectors.update({tk: sec for tk, sec in zip(u["ticker"], u["sector"]) if pd.notna(sec)})
            if "cik" in u.columns:
                ciks.update({tk: int(c) for tk, c in zip(u["ticker"], u["cik"]) if pd.notna(c)})
            print(f"  snapshot {d.date()}: {len(tickers_seen)} tickers", flush=True)
    # always append the current live list as the final snapshot
    r = requests.get(WIKI_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    r.raise_for_status()
    live = _parse_universe_html(r.text)
    today = pd.Timestamp.today().normalize()
    if live is not None:
        members.append((today, set(live["ticker"])))
        if "sector" in live.columns:
            sectors.update({tk: sec for tk, sec in zip(live["ticker"], live["sector"]) if pd.notna(sec)})
        if "cik" in live.columns:
            ciks.update({tk: int(c) for tk, c in zip(live["ticker"], live["cik"]) if pd.notna(c)})
    if not members:
        raise RuntimeError("no snapshots fetched; check network to web.archive.org")

    all_tickers = sorted(set().union(*[m for _, m in members]))
    rows = [{"ticker": tk, "from": min(d for d, m in members if tk in m),
             "to": max(d for d, m in members if tk in m), "sector": sectors.get(tk),
             "cik": ciks.get(tk)} for tk in all_tickers]
    hist = pd.DataFrame(rows)

    counts = {str(d.date()): len(m) for d, m in members}
    bad = {k: v for k, v in counts.items() if not 470 <= v <= 540}
    if bad:
        print(f"  WARNING: snapshot sizes deviating from 500±30: {bad}")
    hist.to_csv(f, index=False)
    (CACHE_DIR / "sp500_history_meta.json").write_text(json.dumps({"every_months": every_months, "snapshots": counts}))
    print(f"[sp500_history] {len(hist)} tickers from {len(members)} snapshots -> {f}")
    return hist


def universe_at(hist: pd.DataFrame, date) -> set[str]:
    """Point-in-time membership: tickers whose [from, to] interval covers `date`."""
    date = pd.Timestamp(date)
    m = hist["from"].isna() | (hist["from"] <= date)
    m &= hist["to"].isna() | (hist["to"] >= date)
    return set(hist.loc[m, "ticker"])


# --------------------------------------------------------------------------- 2. raw prices + corporate actions
def load_raw_and_actions(tickers, period: str = "max", force: bool = False, max_workers: int = 8):
    """Unadjusted OHLCV + actions per ticker. Cached as wide parquets under .cache/.
    Only tickers missing from a cache of the same `period` are downloaded (incremental).
    Returns (raw_prices_wide, actions_wide); columns are a (ticker, field) MultiIndex."""
    CACHE_DIR.mkdir(exist_ok=True)
    pf, af, meta_f = CACHE_DIR / "raw_prices.parquet", CACHE_DIR / "raw_actions.parquet", CACHE_DIR / "raw_meta.json"
    meta = _read_json_file(meta_f) or {}
    tickers = sorted(set(tickers))
    same_period = meta.get("period") == period and pf.exists()
    if not force and same_period and set(tickers) <= set(meta.get("tickers", [])):
        return pd.read_parquet(pf), pd.read_parquet(af)

    todo = tickers if (force or not same_period) else sorted(set(tickers) - set(meta.get("tickers", [])))
    old_p, old_a = (pd.read_parquet(pf), pd.read_parquet(af)) if (todo is not tickers and same_period) else (None, None)

    def one(tk):
        for attempt in range(3):  # Yahoo rate-limits (429) under load: retry with backoff
            try:
                df = yf.download(tk, period=period, auto_adjust=False, actions=True, progress=False, threads=False)
                if df is None or df.empty:
                    if attempt == 2:
                        return tk, None, None
                    time.sleep(3 * (attempt + 1))
                    continue
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                df = df.dropna(subset=["Close"])
                act = df[["Dividends", "Stock Splits"]].dropna(how="all")
                return tk, df[OHLCV], act
            except Exception:
                time.sleep(3 * (attempt + 1))
        return tk, None, None

    prices, actions = {}, {}
    with ThreadPoolExecutor(max_workers) as pool:
        for i, (tk, px, act) in enumerate(pool.map(one, todo)):
            if px is not None:
                prices[tk] = px
                actions[tk] = act
            if (i + 1) % 50 == 0:
                print(f"  raw download {i + 1}/{len(todo)} ({len(prices)} ok)", flush=True)
    parts_p = ([old_p] if old_p is not None and not old_p.empty else []) + \
              ([pd.concat(prices, axis=1)] if prices else [])
    parts_a = ([old_a] if old_a is not None and not old_a.empty else []) + \
              ([pd.concat(actions, axis=1)] if actions else [])
    wide_p = pd.concat(parts_p, axis=1).sort_index(axis=1) if parts_p else pd.DataFrame()
    wide_a = pd.concat(parts_a, axis=1).sort_index(axis=1) if parts_a else pd.DataFrame()
    wide_p, wide_a = wide_p.loc[:, ~wide_p.columns.duplicated()], wide_a.loc[:, ~wide_a.columns.duplicated()]
    wide_p.to_parquet(pf)
    wide_a.to_parquet(af)
    have = sorted(set(wide_p.columns.get_level_values(0))) if not wide_p.empty else []
    meta_f.write_text(json.dumps({"tickers": have, "period": period,
                                   "date": str(pd.Timestamp.today().date()), "count": len(have)}))
    print(f"[raw] {len(have)}/{len(tickers)} tickers cached ({len(todo)} downloaded this run)")
    return wide_p, wide_a


def adjustment_factor(px: pd.DataFrame, act: pd.DataFrame | None) -> pd.Series:
    """C(t): cumulative corporate-action factor using ONLY events with date <= t (point-in-time).

    - split with ratio r at date s: raw price drops by r -> C[s:] *= r
    - dividend a at ex-date d: C[d:] *= prev_close / (prev_close - a)
    """
    n = len(px)
    f = np.ones(n)
    events = []
    if act is not None and len(act):
        for d, row in act.iterrows():
            d = pd.Timestamp(d).tz_localize(None).normalize() if pd.Timestamp(d).tz is not None else pd.Timestamp(d).normalize()
            split = row.get("Stock Splits")
            div = row.get("Dividends")
            if pd.notna(split) and float(split) != 0:
                events.append((d, float(split)))
            if pd.notna(div) and float(div) != 0:
                prev = px["Close"].loc[:d]
                if len(prev) and prev.iloc[-1] > float(div):
                    events.append((d, float(prev.iloc[-1] / (prev.iloc[-1] - float(div)))))
    for d, mult in sorted(events):
        i = px.index.searchsorted(d, side="left")
        if i < n:
            f[i:] *= mult
    return pd.Series(f, index=px.index)


def adjust_prices(px: pd.DataFrame, C: pd.Series) -> pd.DataFrame:
    """adjusted(t) = raw(t) * C(t): OHLC scaled up, volume scaled down."""
    out = px.copy()
    for c in ("Open", "High", "Low", "Close"):
        out[c] = out[c] * C
    out["Volume"] = out["Volume"] / C
    return out


def load_backtest_prices(tickers, period: str = "max", force: bool = False) -> dict[str, pd.DataFrame]:
    """dict ticker -> point-in-time-safe adjusted OHLCV (full history; callers truncate at t)."""
    tickers = sorted(set(tickers) | {BENCHMARK})
    wide_p, wide_a = load_raw_and_actions(tickers, period=period, force=force)
    out = {}
    for tk in sorted(wide_p.columns.get_level_values(0).unique()):
        sub = wide_p[tk]
        if isinstance(sub, pd.Series):
            continue
        px = sub[OHLCV].dropna(subset=["Close"])
        if px.empty:
            continue
        cols = [c for c in ("Dividends", "Stock Splits") if c in sub.columns]
        act = sub[cols].dropna(how="all") if cols else None
        C = adjustment_factor(px, act)
        out[tk] = adjust_prices(px, C)
    return out


def validate_adjusted(out: dict[str, pd.DataFrame], ticker: str, tol: float = 0.001) -> dict:
    """Acceptance check: our latest adjusted close should match yfinance's auto_adjust close
    (which uses all events up to today) within tol."""
    df = yf.download(ticker, period="1mo", auto_adjust=True, progress=False, threads=False)
    if df is None or df.empty:
        return {"ticker": ticker, "ok": None, "detail": "yahoo download failed"}
    close = df["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    ref = float(close.dropna().iloc[-1])
    ours = float(out[ticker]["Close"].dropna().iloc[-1])
    ok = abs(ours / ref - 1) <= tol
    return {"ticker": ticker, "ok": bool(ok), "ours": ours, "yahoo_adjusted": ref, "diff": ours / ref - 1}
