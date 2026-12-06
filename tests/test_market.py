"""MKT-xx: screener/market.py — signal branches, verdict thresholds, Merrill clock,
cache behavior (mocked HTTP), VIX failure handling."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from screener import market as mkt
from screener.market import MarketView, STAGE_SECTORS, VERDICT_POSITION, _months_before, assess_market, load_macro, load_vix
from tests.conftest import fred_series, make_bars


def spy_up(days=260):
    return make_bars(np.linspace(100, 200, days))[["Close"]]


def spy_short():
    return make_bars(np.linspace(100, 110, 30))[["Close"]]


def bull_macro():
    """All macro signals positive: DFF falling, curve steep, CPI low, balance sheet expanding, INDPRO up."""
    dff = fred_series(np.linspace(5.0, 4.0, 200))                       # -1pt over ~3 months
    dgs10 = fred_series(np.full(200, 4.5))
    dgs2 = fred_series(np.full(200, 3.5))                               # spread +1.0
    months = pd.date_range(end="2026-12-01", periods=20, freq="MS")
    cpi = pd.Series(np.linspace(290, 306, 20), index=months)            # yoy = 306/292.6... ~4.6%? tuned below
    cpi.iloc[-13] = 300.0
    cpi.iloc[-16] = 300.0
    cpi.iloc[-4] = 303.0
    cpi.iloc[-1] = 306.0                                                # yoy = 2.0%, falling
    walcl = fred_series(np.linspace(8.0e6, 8.3e6, 60), freq="W-FRI")    # ~+0.8% over the last 3 months
    indpro = fred_series(np.linspace(100, 103, 60), freq="W-FRI")
    return {"DFF": dff, "DGS10": dgs10, "DGS2": dgs2, "CPIAUCSL": cpi, "WALCL": walcl, "INDPRO": indpro}


class TestSignals:
    def test_spy_trend_bull(self):
        view = assess_market(spy_up(), {}, None)
        sig = {s["指標"]: s for s in view.signals}
        assert sig["大盤趨勢（SPY 與 200 日均線）"]["分數"] == 1

    def test_spy_trend_bear(self):
        spy = make_bars(np.linspace(200, 100, 260))[["Close"]]
        view = assess_market(spy, {}, None)
        sig = {s["指標"]: s for s in view.signals}
        assert sig["大盤趨勢（SPY 與 200 日均線）"]["分數"] == -1

    @pytest.mark.parametrize("start,end,expected", [(5.0, 4.0, 1), (4.0, 5.0, -1), (4.5, 4.6, 0)])
    def test_rate_direction(self, start, end, expected):
        macro = {"DFF": fred_series(np.linspace(start, end, 200))}
        view = assess_market(spy_short(), macro, None)
        sig = {s["指標"]: s for s in view.signals}
        assert sig["利率方向（近 3 個月）"]["分數"] == expected

    def test_rate_history_too_short(self):
        macro = {"DFF": fred_series([4.5] * 10)}  # less than 3 months of history
        view = assess_market(spy_short(), macro, None)
        sig = {s["指標"]: s for s in view.signals}
        s = sig["利率方向（近 3 個月）"]
        assert s["分數"] == 0 and "歷史資料不足" in s["判斷"]

    @pytest.mark.parametrize("dgs10,dgs2,expected", [(4.5, 3.5, 1), (4.0, 3.5, 1), (3.9, 3.5, 0), (3.4, 3.5, -1)])
    def test_yield_curve(self, dgs10, dgs2, expected):
        macro = {"DGS10": fred_series([dgs10] * 100), "DGS2": fred_series([dgs2] * 100)}
        view = assess_market(spy_short(), macro, None)
        sig = {s["指標"]: s for s in view.signals}
        assert sig["殖利率曲線（10 年 − 2 年）"]["分數"] == expected

    def test_cpi_low_is_positive(self):
        months = pd.date_range(end="2026-12-01", periods=20, freq="MS")
        cpi = pd.Series(300.0, index=months)
        cpi.iloc[-1] = 306.0   # yoy = 306/300-1 = 2.0% < 3
        cpi.iloc[-4] = 306.5   # 3 months ago
        cpi.iloc[-13] = 300.0  # 12 months ago
        cpi.iloc[-16] = 299.0  # 15 months ago -> past yoy = 306.5/299-1 = 2.5% > 2.0% -> 降溫
        view = assess_market(spy_short(), {"CPIAUCSL": cpi}, None)
        sig = {s["指標"]: s for s in view.signals}
        assert sig["通膨（CPI 年增率）"]["分數"] == 1
        assert view.inflation_up is False

    def test_cpi_high_is_negative(self):
        months = pd.date_range(end="2026-12-01", periods=20, freq="MS")
        cpi = pd.Series(300.0, index=months)
        cpi.iloc[-1] = 330.0   # yoy = 10% > 5
        cpi.iloc[-4] = 310.0
        cpi.iloc[-13] = 300.0
        cpi.iloc[-16] = 295.0  # past yoy = (310/295-1) = 5.1% < 10% -> 上升
        view = assess_market(spy_short(), {"CPIAUCSL": cpi}, None)
        sig = {s["指標"]: s for s in view.signals}
        assert sig["通膨（CPI 年增率）"]["分數"] == -1
        assert view.inflation_up is True

    @pytest.mark.parametrize("change,expected", [(3.0, 1), (-3.0, -1), (0.1, 0)])
    def test_liquidity(self, change, expected):
        # `change` is the TOTAL drift over 60 weeks; ~13 of them fall inside the 3-month window
        walcl = fred_series(np.linspace(8.0e6, 8.0e6 * (1 + change / 100), 60), freq="W-FRI")
        view = assess_market(spy_short(), {"WALCL": walcl}, None)
        sig = {s["指標"]: s for s in view.signals}
        assert sig["流動性（資產負債表近 3 個月）"]["分數"] == expected

    @pytest.mark.parametrize("vix,expected", [(15.0, 1), (22.0, 0), (30.0, -1)])
    def test_vix_bands(self, vix, expected):
        view = assess_market(spy_short(), {}, vix)
        sig = {s["指標"]: s for s in view.signals}
        assert sig["市場波動度（VIX）"]["分數"] == expected

    def test_vix_none_skipped(self):
        view = assess_market(spy_short(), {}, None)
        assert all("VIX" not in s["指標"] for s in view.signals)


class TestVerdictAndClock:
    def test_bull_macro_is_tailwind(self):
        view = assess_market(spy_up(), bull_macro(), 15.0)
        assert view.score >= 3 and view.verdict == "順風"

    def test_bear_macro_is_headwind(self):
        dff = fred_series(np.linspace(4.0, 5.0, 200))
        dgs10, dgs2 = fred_series(np.full(100, 3.4)), fred_series(np.full(100, 3.5))  # inverted
        months = pd.date_range(end="2026-12-01", periods=20, freq="MS")
        cpi = pd.Series(300.0, index=months); cpi.iloc[-1] = 330.0; cpi.iloc[-4] = 310.0; cpi.iloc[-16] = 295.0
        walcl = fred_series(np.linspace(8.3e6, 8.0e6, 60), freq="W-FRI")
        indpro = fred_series(np.linspace(103, 100, 60), freq="W-FRI")
        macro = {"DFF": dff, "DGS10": dgs10, "DGS2": dgs2, "CPIAUCSL": cpi, "WALCL": walcl, "INDPRO": indpro}
        spy = make_bars(np.linspace(200, 100, 260))[["Close"]]
        view = assess_market(spy, macro, 35.0)
        assert view.score <= -2 and view.verdict == "逆風"
        assert view.stage == "停滯性通膨"  # growth down + inflation up

    def test_empty_signals_neutral(self):
        view = assess_market(spy_short(), {}, None)
        assert view.signals == [] and view.verdict == "中性" and view.score == 0

    @pytest.mark.parametrize("growth_up,inflation_up,stage", [
        (True, False, "復甦"), (True, True, "過熱"), (False, True, "停滯性通膨"), (False, False, "衰退"),
    ])
    def test_merrill_clock(self, growth_up, inflation_up, stage):
        months = pd.date_range(end="2026-12-01", periods=20, freq="MS")
        cpi = pd.Series(300.0, index=months)
        if inflation_up:
            cpi.iloc[-1] = 312.0; cpi.iloc[-4] = 306.0; cpi.iloc[-13] = 300.0; cpi.iloc[-16] = 299.0
        else:
            cpi.iloc[-1] = 303.0; cpi.iloc[-4] = 305.0; cpi.iloc[-13] = 300.0; cpi.iloc[-16] = 300.0
        indpro = fred_series(np.linspace(100, 103 if growth_up else 97, 60), freq="W-FRI")
        view = assess_market(spy_short(), {"CPIAUCSL": cpi, "INDPRO": indpro}, None)
        assert view.stage == stage
        assert set(mkt.STAGE_SECTORS[stage]) == view.favor_sectors

    def test_position_ranges(self):
        assert MarketView("復甦", True, False, verdict="順風").position_range == VERDICT_POSITION["順風"]

    def test_months_before(self):
        s = fred_series([1, 2, 3, 4], end="2026-12-04")
        assert _months_before(s, 0) == pytest.approx(4.0)
        assert np.isnan(_months_before(s, 12))  # nothing a year old
        assert np.isnan(_months_before(pd.Series(dtype=float), 3))


class TestCachedLoaders:
    def test_read_fred_caches_for_today(self, tmp_path, monkeypatch):
        monkeypatch.setattr(mkt, "CACHE_DIR", tmp_path)
        calls = {"n": 0}

        class Resp:
            text = "observation_date,DGS10\n2026-12-01,4.0\n2026-12-02,4.1\n"

            def raise_for_status(self):
                calls["n"] += 1

        monkeypatch.setattr(mkt.requests, "get", lambda *a, **k: Resp())
        s1 = mkt._read_fred("DGS10")
        assert calls["n"] == 1 and len(s1) == 2
        s2 = mkt._read_fred("DGS10")  # same day -> served from cache
        assert calls["n"] == 1 and s1.equals(s2)
        mkt._read_fred("DGS10", force=True)  # force -> downloads again
        assert calls["n"] == 2

    def test_load_macro_skips_failing_series(self, tmp_path, monkeypatch):
        monkeypatch.setattr(mkt, "CACHE_DIR", tmp_path)

        def fake_get(url, timeout=30):
            if "DGS10" in url:
                class R:
                    text = "observation_date,DGS10\n2026-12-01,4.0\n"

                    def raise_for_status(self):
                        pass
                return R()
            raise ConnectionError("boom")

        monkeypatch.setattr(mkt.requests, "get", fake_get)
        out = load_macro()
        assert "DGS10" in out and "DGS2" not in out

    def test_load_vix_failure_returns_none(self, tmp_path, monkeypatch):
        monkeypatch.setattr(mkt, "CACHE_DIR", tmp_path)

        def boom(*a, **k):
            raise RuntimeError("no network")

        monkeypatch.setattr(mkt.yf, "download", boom)
        assert load_vix(force=True) is None

    def test_load_vix_value_and_cache(self, tmp_path, monkeypatch):
        monkeypatch.setattr(mkt, "CACHE_DIR", tmp_path)
        calls = {"n": 0}

        def fake_dl(*a, **k):
            calls["n"] += 1
            idx = pd.bdate_range("2026-11-01", periods=5)
            return pd.DataFrame({"Close": pd.Series(np.linspace(20, 24, 5), index=idx)})

        monkeypatch.setattr(mkt.yf, "download", fake_dl)
        assert load_vix(force=True) == pytest.approx(24.0)
        assert load_vix() == pytest.approx(24.0) and calls["n"] == 1  # cached
