"""Data access. Free sources only (Yahoo Finance via yfinance, Wikipedia, SEC-free macro data later).

Raw downloads are cached under .cache/ so the app does not re-download on every rerun.
"""
from __future__ import annotations

import io
import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

CACHE_DIR = Path(__file__).resolve().parent.parent / ".cache"
UNIVERSE_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
BENCHMARK = "SPY"
OHLCV = ["Open", "High", "Low", "Close", "Volume"]


def _read_meta(name: str) -> dict:
    f = CACHE_DIR / f"{name}_meta.json"
    return json.loads(f.read_text()) if f.exists() else {}


def _write_meta(name: str, meta: dict) -> None:
    (CACHE_DIR / f"{name}_meta.json").write_text(json.dumps(meta))


def _progress(progress, done: int, total: int, text: str) -> None:
    if progress is not None:
        progress.progress(min(done, total), text=text)


def load_universe(force: bool = False) -> pd.DataFrame:
    """Current S&P 500 constituents with company name and GICS sector."""
    CACHE_DIR.mkdir(exist_ok=True)
    f = CACHE_DIR / "universe.csv"
    if force or not f.exists():
        resp = requests.get(UNIVERSE_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
        resp.raise_for_status()
        table = pd.read_html(io.StringIO(resp.text))[0]
        u = table[["Symbol", "Security", "GICS Sector"]].rename(
            columns={"Symbol": "ticker", "Security": "name", "GICS Sector": "sector"})
        u["ticker"] = u["ticker"].str.replace(".", "-", regex=False)
        u.to_csv(f, index=False)
    return pd.read_csv(f)


def _split_batch(batch: pd.DataFrame, tickers: list[str]) -> dict[str, pd.DataFrame]:
    out = {}
    for tk in tickers:
        try:
            sub = batch[tk]
        except (KeyError, TypeError):
            continue
        if isinstance(sub, pd.Series):
            continue
        sub = sub[OHLCV].dropna(subset=["Close"])
        if len(sub):
            out[tk] = sub
    return out


def _download_one(ticker: str, period: str) -> tuple[str, pd.DataFrame | None]:
    try:
        df = yf.download(ticker, period=period, auto_adjust=True, progress=False, threads=False)
        if df is None or df.empty or isinstance(df.columns, pd.MultiIndex):
            return ticker, None
        return ticker, df[OHLCV].dropna(subset=["Close"])
    except Exception:
        return ticker, None


def load_prices(tickers: list[str], period: str = "2y", force: bool = False, progress=None) -> dict[str, pd.DataFrame]:
    """Adjusted daily bars for every ticker. Reused only if downloaded on the same local day."""
    CACHE_DIR.mkdir(exist_ok=True)
    f = CACHE_DIR / "prices.parquet"
    meta = _read_meta("prices")
    if not force and f.exists() and meta.get("date") == date.today().isoformat() and set(tickers) <= set(meta.get("tickers", [])):
        batch = pd.read_parquet(f)
        return {tk: d for tk, d in _split_batch(batch, tickers + [BENCHMARK]).items()}

    tickers = sorted(set(tickers) | {BENCHMARK})
    _progress(progress, 0, 100, "下載歷史價格中（首次約需 1–2 分鐘）…")
    try:
        batch = yf.download(tickers, period=period, auto_adjust=True, group_by="ticker", threads=8, progress=False)
        prices = _split_batch(batch, tickers) if isinstance(batch.columns, pd.MultiIndex) else {}
    except Exception:
        prices = {}
    missing = [tk for tk in tickers if tk not in prices]
    if missing:  # fall back to one request per ticker
        with ThreadPoolExecutor(8) as pool:
            for i, (tk, df) in enumerate(pool.map(lambda x: _download_one(x, period), missing)):
                if df is not None:
                    prices[tk] = df
                _progress(progress, int(100 * (i + 1) / len(missing)), f"逐一下載中：{i + 1}/{len(missing)}")
    if BENCHMARK not in prices:
        raise RuntimeError("無法取得 SPY 基準價格，請稍後按「重新下載」再試。")
    wide = pd.concat({tk: d for tk, d in prices.items()}, axis=1).sort_index(axis=1)
    wide.to_parquet(f)
    _write_meta("prices", {"date": date.today().isoformat(), "tickers": sorted(prices), "count": len(prices)})
    _progress(progress, 100, 100, f"價格下載完成：{len(prices)} 檔")
    return prices


FUND_KEYS = {
    "roe": "returnOnEquity",
    "return_on_capital": "returnOnCapital",
    "debt_to_equity_raw": "debtToEquity",
    "forward_pe": "forwardPE",
    "trailing_eps": "trailingEps",
    "forward_eps": "forwardEps",
    "total_debt": "totalDebt",
    "free_cashflow": "freeCashflow",
}


def _fetch_fundamentals(ticker: str) -> dict:
    try:
        info = yf.Ticker(ticker).info or {}
    except Exception:
        info = {}
    row = {"ticker": ticker}
    for col, key in FUND_KEYS.items():
        row[col] = info.get(key)
    return row


def load_fundamentals(tickers: list[str], force: bool = False, download: bool = True,
                      progress=None) -> pd.DataFrame | None:
    """Fundamental figures from Yahoo. Approximations of the client's definitions, see README.

    Returns None when there is no cached file and `download` is False.
    """
    CACHE_DIR.mkdir(exist_ok=True)
    f = CACHE_DIR / "fundamentals.parquet"
    meta = _read_meta("fundamentals")
    if not force and f.exists() and date.today().toordinal() - date.fromisoformat(meta["date"]).toordinal() < 7:
        return pd.read_parquet(f)
    if not download:
        return None

    rows = []
    _progress(progress, 0, 100, "下載財務數據中（約 3–5 分鐘，只需做一次）…")
    with ThreadPoolExecutor(8) as pool:
        for i, row in enumerate(pool.map(_fetch_fundamentals, tickers)):
            rows.append(row)
            _progress(progress, int(100 * (i + 1) / len(tickers)), 100, f"財務數據：{i + 1}/{len(tickers)}")
    fund = pd.DataFrame(rows).set_index("ticker")
    # Yahoo reports debt/equity in percent
    fund["debt_to_equity"] = fund["debt_to_equity_raw"] / 100
    # expected EPS growth proxy: next fiscal year vs trailing fiscal year
    growth = (fund["forward_eps"] / fund["trailing_eps"] - 1) * 100
    fund["eps_growth"] = growth.where((fund["trailing_eps"] > 0) & (fund["forward_eps"] > 0))
    fund["peg"] = fund["forward_pe"] / fund["eps_growth"].where(fund["eps_growth"] > 0)
    fund["debt_to_fcf"] = (fund["total_debt"] / fund["free_cashflow"]).where(fund["free_cashflow"] > 0)
    fund = fund.drop(columns=["debt_to_equity_raw"])
    fund.to_parquet(f)
    _write_meta("fundamentals", {"date": date.today().isoformat(), "count": int(fund["roe"].notna().sum())})
    _progress(progress, 100, 100, "財務數據下載完成")
    return fund
