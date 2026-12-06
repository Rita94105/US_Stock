"""DAT-xx: screener/data.py — all network calls mocked; cache/force/fallback logic verified
against a tmp cache dir (the real .cache/ is never touched)."""
import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from screener import data as dat
from tests.conftest import make_bars


@pytest.fixture
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(dat, "CACHE_DIR", tmp_path)
    return tmp_path


OHLCV = dat.OHLCV


def wide_batch(prices: dict) -> pd.DataFrame:
    return pd.concat(prices, axis=1).sort_index(axis=1)


class FakeResp:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass


UNIVERSE_HTML = """
<html><body><table>
<tr><th>Symbol</th><th>Security</th><th>GICS Sector</th><th>GICS Sub-Industry</th></tr>
<tr><td>AAPL</td><td>Apple Inc.</td><td>Information Technology</td><td>x</td></tr>
<tr><td>BRK.B</td><td>Berkshire Hathaway</td><td>Financials</td><td>y</td></tr>
</table></body></html>
"""


class TestUniverse:
    def test_parse_and_dot_conversion(self, tmp_cache, monkeypatch):
        monkeypatch.setattr(dat.requests, "get", lambda *a, **k: FakeResp(UNIVERSE_HTML))
        u = dat.load_universe()
        assert list(u.columns) == ["ticker", "name", "sector"]
        assert set(u["ticker"]) == {"AAPL", "BRK-B"}  # '.' -> '-'

    def test_cache_reuse_same_day(self, tmp_cache, monkeypatch):
        monkeypatch.setattr(dat.requests, "get", lambda *a, **k: FakeResp(UNIVERSE_HTML))
        dat.load_universe()

        def boom(*a, **k):
            raise AssertionError("HTTP called despite fresh cache")

        monkeypatch.setattr(dat.requests, "get", boom)
        assert len(dat.load_universe()) == 2
        assert len(dat.load_universe()) == 2


class TestSplitBatch:
    def test_extracts_and_drops_nan_close(self):
        a = make_bars([100, 101, 102])
        b = make_bars([50, 51, 52])
        b.loc[b.index[1], "Close"] = np.nan  # will be dropped by dropna
        batch = wide_batch({"AAA": a, "BBB": b})
        out = dat._split_batch(batch, ["AAA", "BBB", "MISSING"])
        assert set(out) == {"AAA", "BBB"}
        assert len(out["BBB"]) == 2
        assert list(out["AAA"].columns) == OHLCV


class TestLoadPrices:
    def test_batch_download_and_cache(self, tmp_cache, monkeypatch):
        prices = {"AAA": make_bars(np.linspace(100, 110, 50)), "SPY": make_bars(np.linspace(400, 410, 50))}
        calls = {"n": 0}

        def fake_dl(tickers, **kw):
            calls["n"] += 1
            return wide_batch(prices)

        monkeypatch.setattr(dat.yf, "download", fake_dl)
        out = dat.load_prices(["AAA"])
        assert set(out) == {"AAA", "SPY"} and calls["n"] == 1
        meta = json.loads((tmp_cache / "prices_meta.json").read_text())
        assert meta["date"] == date.today().isoformat() and meta["count"] == 2

        monkeypatch.setattr(dat.yf, "download", lambda *a, **k: (_ for _ in ()).throw(AssertionError("re-downloaded")))
        out2 = dat.load_prices(["AAA"])  # fresh cache -> no download
        assert set(out2) == {"AAA", "SPY"}

    def test_force_redownloads(self, tmp_cache, monkeypatch):
        prices = {"AAA": make_bars([100.0] * 40), "SPY": make_bars([400.0] * 40)}
        monkeypatch.setattr(dat.yf, "download", lambda *a, **k: wide_batch(prices))
        dat.load_prices(["AAA"])
        calls = {"n": 0}

        def counting(*a, **k):
            calls["n"] += 1
            return wide_batch(prices)

        monkeypatch.setattr(dat.yf, "download", counting)
        dat.load_prices(["AAA"], force=True)
        assert calls["n"] == 1

    def test_missing_spy_raises(self, tmp_cache, monkeypatch):
        monkeypatch.setattr(dat.yf, "download", lambda *a, **k: wide_batch({"AAA": make_bars([100.0] * 40)}))
        monkeypatch.setattr(dat, "_download_one", lambda tk, period: (tk, None))
        with pytest.raises(RuntimeError, match="SPY"):
            dat.load_prices(["AAA"])

    def test_batch_failure_falls_back_to_single(self, tmp_cache, monkeypatch):
        def boom(*a, **k):
            raise ConnectionError("batch failed")

        monkeypatch.setattr(dat.yf, "download", boom)
        single = {"AAA": make_bars(np.linspace(100, 105, 40)), "SPY": make_bars(np.linspace(400, 405, 40))}
        monkeypatch.setattr(dat, "_download_one", lambda tk, period: (tk, single[tk]))
        out = dat.load_prices(["AAA"])
        assert set(out) == {"AAA", "SPY"}


class TestFundamentals:
    # keyed by Yahoo's info field names; the fake fetcher runs the real FUND_KEYS mapping
    INFO = {
        "AAA": dict(returnOnEquity=0.25, debtToEquity=40.0, forwardPE=20.0, trailingPE=25.0,
                    trailingEps=4.0, forwardEps=5.0, totalDebt=1000.0, freeCashflow=500.0,
                    operatingCashflow=600.0, grossMargins=0.4, operatingMargins=0.3, profitMargins=0.2,
                    revenueGrowth=0.1, earningsGrowth=0.2, priceToBook=5.0, enterpriseToEbitda=15.0,
                    enterpriseToRevenue=6.0, beta=1.1, dividendYield=0.01, marketCap=1e9, ebitda=200.0,
                    returnOnCapital=0.18),
        "BBB": dict(returnOnEquity=None, debtToEquity=None, forwardPE=None, trailingPE=None,
                    trailingEps=-1.0, forwardEps=5.0, totalDebt=100.0, freeCashflow=-50.0,
                    operatingCashflow=None, grossMargins=None, operatingMargins=None, profitMargins=None,
                    revenueGrowth=None, earningsGrowth=None, priceToBook=None, enterpriseToEbitda=None,
                    enterpriseToRevenue=None, beta=None, dividendYield=None, marketCap=None, ebitda=None,
                    returnOnCapital=None),
    }

    def fake_fetch(self, tk):
        info = self.INFO[tk]
        row = {"ticker": tk}
        for col, key in dat.FUND_KEYS.items():
            row[col] = info.get(key)
        return row

    def test_derived_columns(self, tmp_cache, monkeypatch):
        monkeypatch.setattr(dat, "_fetch_fundamentals", self.fake_fetch)
        fund = dat.load_fundamentals(["AAA", "BBB"])
        assert fund.loc["AAA", "debt_to_equity"] == pytest.approx(0.40)          # percent -> fraction
        assert fund.loc["AAA", "eps_growth"] == pytest.approx(25.0)             # (5/4 - 1) * 100
        assert fund.loc["AAA", "peg"] == pytest.approx(0.8)                     # 20 / 25
        assert fund.loc["AAA", "debt_to_fcf"] == pytest.approx(2.0)             # 1000 / 500
        # BBB: negative trailing EPS -> no growth/peg; negative FCF -> no debt_to_fcf
        assert np.isnan(fund.loc["BBB", "eps_growth"])
        assert np.isnan(fund.loc["BBB", "peg"])
        assert np.isnan(fund.loc["BBB", "debt_to_fcf"])

    def test_cache_and_version(self, tmp_cache, monkeypatch):
        monkeypatch.setattr(dat, "_fetch_fundamentals", self.fake_fetch)
        dat.load_fundamentals(["AAA"], force=True)
        # fresh cache, download=False -> served from file without fetching
        monkeypatch.setattr(dat, "_fetch_fundamentals", lambda tk: (_ for _ in ()).throw(AssertionError("fetched")))
        assert dat.load_fundamentals(["AAA"], download=False) is not None
        # stale version -> treated as not loaded
        meta_f = tmp_cache / "fundamentals_meta.json"
        meta = json.loads(meta_f.read_text())
        meta["version"] = -1
        meta_f.write_text(json.dumps(meta))
        assert dat.load_fundamentals(["AAA"], download=False) is None

    def test_no_cache_no_download_returns_none(self, tmp_cache):
        assert dat.load_fundamentals(["AAA"], download=False) is None
        st = dat.fundamentals_status()
        assert st["loaded"] is False


class TestLoadHistory:
    def test_download_and_cache(self, tmp_cache, monkeypatch):
        df = make_bars(np.linspace(100, 120, 60))
        calls = {"n": 0}

        def fake_dl(ticker, **kw):
            calls["n"] += 1
            return df

        monkeypatch.setattr(dat.yf, "download", fake_dl)
        out = dat.load_history("AAA")
        assert len(out) == 60 and calls["n"] == 1
        monkeypatch.setattr(dat.yf, "download", lambda *a, **k: (_ for _ in ()).throw(AssertionError("fetched")))
        assert len(dat.load_history("AAA")) == 60  # from cache

    def test_failure_returns_none(self, tmp_cache, monkeypatch):
        monkeypatch.setattr(dat.yf, "download", lambda *a, **k: None)
        assert dat.load_history("AAA", force=True) is None
