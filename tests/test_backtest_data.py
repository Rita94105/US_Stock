"""Backtest-data tests: point-in-time adjustment factor, universe intervals, Wayback parsing
(mocked), adjusted-price acceptance logic."""
import json
import numpy as np
import pandas as pd
import pytest

from screener import backtest_data as bd
from tests.conftest import make_bars


class TestAdjustmentFactor:
    def test_no_events(self):
        px = make_bars(np.linspace(100, 110, 10))
        C = bd.adjustment_factor(px, None)
        assert (C == 1.0).all()

    def test_split_scales_factor_from_event_date_only(self):
        px = make_bars(np.linspace(100, 200, 20))  # raw price doubles then halves at split
        dates = px.index
        act = pd.DataFrame({"Dividends": [0.0], "Stock Splits": [2.0]}, index=[dates[10]])
        C = bd.adjustment_factor(px, act)
        assert C.iloc[:10].tolist() == [1.0] * 10          # point-in-time: event not yet known
        assert C.iloc[10:].tolist() == pytest.approx([2.0] * 10)

    def test_dividend_factor_uses_prev_close(self):
        close = np.full(20, 100.0)
        px = make_bars(close)
        act = pd.DataFrame({"Dividends": [1.0], "Stock Splits": [0.0]}, index=[px.index[10]])
        C = bd.adjustment_factor(px, act)
        assert C.iloc[9] == pytest.approx(1.0)
        assert C.iloc[10] == pytest.approx(100.0 / 99.0)   # prev_close/(prev_close - div)

    def test_adjusted_price_continuity_at_split(self):
        # raw: 100..109 then split 2:1 -> raw halves to ~55
        raw_close = np.concatenate([np.linspace(100, 109, 10), np.linspace(55, 60, 10)])
        px = make_bars(raw_close)
        act = pd.DataFrame({"Dividends": [0.0], "Stock Splits": [2.0]}, index=[px.index[10]])
        C = bd.adjustment_factor(px, act)
        adj = bd.adjust_prices(px, C)
        # adjusted close should be continuous across the split (no 2x jump)
        jump = adj["Close"].iloc[10] / adj["Close"].iloc[9] - 1
        assert abs(jump) < 0.05
        assert np.allclose(adj["Volume"].iloc[10:].to_numpy(), px["Volume"].iloc[10:].to_numpy() / 2.0)

    def test_tz_aware_action_dates_normalized(self):
        px = make_bars(np.linspace(100, 110, 10))
        ts = pd.Timestamp("2025-01-10 00:00:00-05:00")  # tz-aware, like yfinance actions
        act = pd.DataFrame({"Dividends": [0.0], "Stock Splits": [2.0]}, index=[ts])
        C = bd.adjustment_factor(px, act)
        i = px.index.searchsorted(pd.Timestamp("2025-01-10"))
        assert (C.iloc[:i] == 1.0).all() and (C.iloc[i:] == 2.0).all()


class TestUniverse:
    def test_universe_at(self):
        hist = pd.DataFrame({
            "ticker": ["AAA", "BBB", "CCC"],
            "from": pd.to_datetime(["2020-01-01", "2021-06-01", "2019-01-01"]),
            "to": pd.to_datetime(["2022-01-01", "2262-01-01", "2020-12-31"]),
        })
        assert bd.universe_at(hist, "2020-06-01") == {"AAA", "CCC"}
        assert bd.universe_at(hist, "2021-06-01") == {"AAA", "BBB"}  # AAA still in until 2022-01-01
        assert bd.universe_at(hist, "2023-01-01") == {"BBB"}

    def test_fetch_history_builds_intervals(self, tmp_path, monkeypatch):
        monkeypatch.setattr(bd, "CACHE_DIR", tmp_path)
        monkeypatch.setattr(bd, "_cdx_snapshots", lambda *a, **kw: ["20200101000000", "20210101000000"])
        snaps = {
            "20200101000000": (pd.Timestamp("2020-01-01"), {"AAA", "BBB"}),
            "20210101000000": (pd.Timestamp("2021-01-01"), {"BBB", "CCC"}),
        }
        monkeypatch.setattr(bd, "_fetch_snapshot", lambda ts: (snaps[ts][0], pd.DataFrame({"ticker": sorted(snaps[ts][1])})))

        class R:
            text = "<table><tr><th>Symbol</th><th>Security</th><th>GICS Sector</th></tr><tr><td>CCC</td><td>C</td><td>X</td></tr></table>"

            def raise_for_status(self):
                pass

        monkeypatch.setattr(bd.requests, "get", lambda *a, **k: R())
        hist = bd.fetch_sp500_history()
        row = hist.set_index("ticker")
        assert str(row.loc["AAA", "from"].date()) == "2020-01-01" and str(row.loc["AAA", "to"].date()) == "2020-01-01"
        assert str(row.loc["BBB", "from"].date()) == "2020-01-01"
        assert row.loc["BBB", "to"] >= pd.Timestamp("2021-01-01")
        assert str(row.loc["CCC", "from"].date()) == "2021-01-01"
        # cache written, with the snapshot cadence that built it
        assert (tmp_path / "sp500_history.csv").exists()
        assert json.loads((tmp_path / "sp500_history_meta.json").read_text())["every_months"] == 3

    def test_parse_older_table_headers(self):
        html = ("<table><tr><th>Ticker symbol</th><th>Company</th><th>GICS Sector</th></tr>"
                "<tr><td>BRK.B</td><td>Berkshire</td><td>Financials</td></tr></table>")
        u = bd._parse_universe_html(html)
        assert u is not None and u.iloc[0]["ticker"] == "BRK-B" and u.iloc[0]["sector"] == "Financials"

    def test_parse_table_without_sector(self):
        html = "<table><tr><th>Symbol</th><th>Security</th></tr><tr><td>AAPL</td><td>Apple</td></tr></table>"
        u = bd._parse_universe_html(html)
        assert u is not None and u.iloc[0]["name"] == "Apple" and pd.isna(u.iloc[0]["sector"])

    def test_env_url_override(self, tmp_path, monkeypatch):
        monkeypatch.setattr(bd, "CACHE_DIR", tmp_path)
        csv = tmp_path / "hist.csv"
        pd.DataFrame({"ticker": ["X"], "from": ["2020-01-01"], "to": ["2021-01-01"]}).to_csv(csv, index=False)
        monkeypatch.setenv("SP500_HISTORY_URL", str(csv))
        hist = bd.fetch_sp500_history()
        assert hist.iloc[0]["ticker"] == "X"

    def test_cdx_parses_valid_rows(self, monkeypatch):
        rows = [["urlkey", "timestamp", "original"],
                ["k", "20200101000000", "u"], ["k", "20210601000000", "u"]]

        class R:
            status_code, text = 200, "[...]"
            def raise_for_status(self): pass
            def json(self): return rows

        monkeypatch.setattr(bd.requests, "get", lambda *a, **k: R())
        assert bd._cdx_snapshots(every_months=6) == ["20200101000000", "20210601000000"]

    def test_cdx_retries_and_raises_clear_error_on_non_json_body(self, monkeypatch):
        # archive.org throttling can return 200 with an empty/HTML body; must NOT surface as a
        # bare JSONDecodeError ("Expecting value: line 1 column 1 (char 0)")
        class R:
            status_code, text, headers = 200, "<html>throttled</html>", {"Content-Type": "text/html"}
            def raise_for_status(self): pass
            def json(self): raise ValueError("Expecting value: line 1 column 1 (char 0)")

        monkeypatch.setattr(bd.requests, "get", lambda *a, **k: R())
        monkeypatch.setattr(bd.time, "sleep", lambda s: None)
        with pytest.raises(RuntimeError, match="Wayback CDX"):
            bd._cdx_snapshots()

    def test_corrupt_history_meta_triggers_rebuild_not_crash(self, tmp_path, monkeypatch):
        # an interrupted write can leave sp500_history_meta.json empty; json.loads("") would raise
        # JSONDecodeError - treat it as "no meta" and rebuild instead
        monkeypatch.setattr(bd, "CACHE_DIR", tmp_path)
        pd.DataFrame({"ticker": ["AAA"], "from": ["2020-01-01"], "to": ["2021-01-01"], "cik": [1]}
                     ).to_csv(tmp_path / "sp500_history.csv", index=False)
        (tmp_path / "sp500_history_meta.json").write_text("")
        monkeypatch.setattr(bd, "_cdx_snapshots", lambda *a, **kw: ["20200101000000"])
        monkeypatch.setattr(bd, "_fetch_snapshot",
                            lambda ts: (pd.Timestamp("2020-01-01"), pd.DataFrame({"ticker": ["AAA"]})))

        class R:
            text = "<table><tr><th>Symbol</th></tr><tr><td>AAA</td></tr></table>"
            def raise_for_status(self): pass

        monkeypatch.setattr(bd.requests, "get", lambda *a, **k: R())
        hist = bd.fetch_sp500_history()
        assert hist.iloc[0]["ticker"] == "AAA"
        assert json.loads((tmp_path / "sp500_history_meta.json").read_text())["every_months"] == 3


class TestLoadBacktestPrices:
    def test_adjusts_and_includes_spy(self, monkeypatch):
        def fake_raw(tickers, period="max", force=False, max_workers=8):
            px = {tk: make_bars(np.linspace(100, 200, 300)) for tk in tickers}
            act = {tk: pd.DataFrame(columns=["Dividends", "Stock Splits"]) for tk in tickers}
            return pd.concat(px, axis=1).sort_index(axis=1), pd.concat(act, axis=1).sort_index(axis=1)

        monkeypatch.setattr(bd, "load_raw_and_actions", fake_raw)
        out = bd.load_backtest_prices(["AAA", "BBB"])
        assert set(out) == {"AAA", "BBB", "SPY"}  # benchmark always included
        assert list(out["AAA"].columns) == ["Open", "High", "Low", "Close", "Volume"]
        # no events -> adjusted == raw
        assert out["AAA"]["Close"].iloc[-1] == pytest.approx(200.0)
