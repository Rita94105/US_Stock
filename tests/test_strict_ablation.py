"""Attribution helpers of the document-faithful ("strict") rules and the post-exit returns."""
import numpy as np
import pandas as pd
import pytest

import ablation as ab
import backtest as bt
import strict_ablation as sa
from screener.indicators import IndicatorParams
from screener.strict_rules import SELL_LABELS, strict_conditions, strict_passed, strict_passed_except
from screener.screen import Thresholds
from tests.conftest import GOOD_ROW, make_bars

TH = Thresholds()


def strict_snapshot():
    """Three names: all strict conditions met / only AO missing / AO and RSI-MFI missing."""
    rows = {"AAA": dict(dif=1.0, dea=0.5, close=110.0, vwma=100.0, sma=99.0, aroon_up=80.0, aroon_down=10.0,
                        ao_rising=True, rsi=60.0, mfi=60.0, ema_short_val=105.0, ema_mid_val=100.0,
                        vp_val=90.0, vp_poc=95.0),
            "BBB": dict(ao_rising=False), "CCC": dict(ao_rising=False, rsi=80.0)}
    # GOOD_ROW has no ema_short_val (a strict-only column): default it for every name
    return pd.DataFrame({k: {**GOOD_ROW, "ema_short_val": 105.0, **v} for k, v in rows.items()}).T


class TestStrictPassedExcept:
    def test_nothing_excluded_is_the_full_rule(self):
        snap = strict_snapshot()
        pd.testing.assert_series_equal(strict_passed_except()(snap, TH), strict_passed(snap, TH))

    def test_dropping_a_condition_only_adds_names(self):
        snap = strict_snapshot()
        full = strict_passed(snap, TH)
        ao = strict_passed_except(("ao_positive_rising",))(snap, TH)
        assert list(full[full].index) == ["AAA"]
        assert list(ao[ao].index) == ["AAA", "BBB"]            # CCC still fails the RSI/MFI band
        assert (~full | ao).all()                               # nobody passes the shorter rule and fails the full one

    def test_unknown_key_is_harmless(self):
        snap = strict_snapshot()
        pd.testing.assert_series_equal(strict_passed_except(("not_a_condition",))(snap, TH), strict_passed(snap, TH))

    def test_variants(self):
        v = sa.entry_variants()
        assert len(v) == 8 and v[0][1] is None
        assert all(callable(fn) for _, fn in v[1:])
        snap = pd.DataFrame({k: {**GOOD_ROW, "ema_short_val": 105.0, "ao_rising": True, **v}
                             for k, v in {"AAA": {}, "BBB": {"rsi": 75.0}}.items()}).T
        assert (sa.entry_variants()[-1][1](snap, TH)).all()


class TestExits:
    def trades(self):
        d = lambda i: pd.Timestamp("2026-01-05") + pd.Timedelta(days=i)
        ev = list(SELL_LABELS)
        return pd.DataFrame([
            {"date": d(0), "ticker": "A", "side": "BUY", "shares": 1.0, "value": 100.0, "pnl": 0.0, "reason": "entry"},
            {"date": d(0), "ticker": "B", "side": "BUY", "shares": 1.0, "value": 100.0, "pnl": 0.0, "reason": "entry"},
            {"date": d(0), "ticker": "C", "side": "BUY", "shares": 1.0, "value": 100.0, "pnl": 0.0, "reason": "entry"},
            {"date": d(1), "ticker": "A", "side": "SELL", "shares": 1.0, "value": 99.0, "pnl": -1.0, "reason": ev[0]},
            {"date": d(2), "ticker": "B", "side": "SELL", "shares": 1.0, "value": 98.0, "pnl": -2.0, "reason": f"{ev[0]} + {ev[1]}"},
            {"date": d(3), "ticker": "C", "side": "SELL", "shares": 1.0, "value": 104.0, "pnl": 4.0, "reason": ev[1]},
        ])

    def test_group(self):
        ev = list(SELL_LABELS)
        assert sa.exit_group(ev[3]) == SELL_LABELS[ev[3]]
        assert sa.exit_group(f"{ev[0]} + {ev[1]}") == sa.MULTI

    def test_events_table(self):
        cal = pd.bdate_range("2026-01-05", "2026-01-30")
        e = sa.exit_events(self.trades(), cal)
        e = e.set_index("event")
        first, second = SELL_LABELS[ev_first], SELL_LABELS[ev_second]
        assert e.loc[first, "fires"] == 2 and e.loc[first, "n_alone"] == 1        # alone once, once with another
        assert e.loc[first, "pnl_pct_alone"] == pytest.approx(-1 / 99)
        assert e.loc[second, "fires"] == 2 and e.loc[second, "pnl_pct_alone"] == pytest.approx(4 / 104)
        assert e.loc[second, "hold_days_alone"] == pytest.approx(3.0)
        assert e.loc[sa.MULTI, "n_alone"] == 1 and e.loc[sa.MULTI, "pnl_pct_alone"] == pytest.approx(-2 / 98)
        assert e["share_of_exits"].sum() > 1                    # a two-event exit counts for both events

    def test_empty(self):
        assert sa.exit_events(pd.DataFrame(), pd.bdate_range("2026-01-05", periods=5)).empty


ev_first, ev_second = list(SELL_LABELS)[:2]


class TestPostExit:
    def test_return_after_the_sale_minus_spy(self):
        cal = pd.bdate_range("2026-01-05", periods=30)
        stock = pd.DataFrame({"Open": 100.0, "Close": 100.0}, index=cal)
        stock.loc[cal[5]:, "Close"] = 110.0                  # +10% from five trading days after the sale on
        spy = pd.DataFrame({"Open": 1.0, "Close": 1.0}, index=cal)
        spy.loc[cal[5], "Close"] = 1.01                        # SPY +1% over the same days
        spy.loc[cal[10], "Close"] = 1.02
        trades = pd.DataFrame([{"date": cal[0], "ticker": "A", "side": "SELL", "reason": "x"},
                               {"date": cal[0], "ticker": "NOPE", "side": "SELL", "reason": "x"}])
        out = ab.post_exit_returns(trades, {"A": stock, "SPY": spy}, cal, horizons=(5, 10))
        row = out.set_index("reason").loc["x"]
        assert row["n_sells"] == 1                              # the unknown ticker is skipped
        assert row["5 日"] == pytest.approx(0.10 - 0.01)
        assert row["10 日"] == pytest.approx(0.10 - 0.02)

    def test_grouping_and_short_calendar(self):
        cal = pd.bdate_range("2026-01-05", periods=8)
        px = {"A": make_bars(np.full(8, 100.0), start="2026-01-05"), "SPY": make_bars(np.full(8, 1.0), start="2026-01-05")}
        trades = pd.DataFrame([{"date": cal[0], "ticker": "A", "side": "SELL", "reason": "r1"},
                               {"date": cal[1], "ticker": "A", "side": "SELL", "reason": "r2"}])
        out = ab.post_exit_returns(trades, px, cal, horizons=(5, 21), group=lambda r: "g" + r[-1]).set_index("reason")
        assert out.loc["g1", "5 日"] == pytest.approx(0.0) and out.loc["g2", "5 日"] == pytest.approx(0.0)
        assert "21 日" in out.columns and out["21 日"].isna().all()   # never 21 days left in the calendar


class TestStrictPassFnInEngine:
    def test_engine_uses_strict_pass_fn(self):
        """The engine must screen with strict_pass_fn: a function that passes everything makes
        every name qualify on every screening day, one that passes nothing makes none do."""
        rng = np.random.default_rng(5)
        prices = {}
        for i, tk in enumerate(["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "SPY"]):
            close = 100 + np.cumsum(rng.normal(0.25 + 0.05 * i, 1.0, 450))
            prices[tk] = make_bars(close, start="2023-06-01", volume=1e6 + rng.integers(-1e5, 1e5, 450).astype(float))
        panel = bt.build_panel(prices, None, IndicatorParams(), pd.Timestamp("2024-07-01"))
        fn = bt.make_snapshot_fn(panel)
        from screener.strict_rules import compute_sell_events
        from screener.indicators import compute_daily_indicators
        frames = []
        for tk, df in prices.items():
            if tk != "SPY":
                ev = compute_sell_events(compute_daily_indicators(df, IndicatorParams()))
                ev["ticker"] = tk
                frames.append(ev)
        events = pd.concat(frames).set_index("ticker", append=True).sort_index()
        events.index.names = ["date", "ticker"]
        start, end = prices["SPY"].index[330].date(), prices["SPY"].index[-1].date()
        kw = dict(top_n=15)
        all_on = sa.run_strict(prices, fn, events, start, end, "event_two", "weekly",
                               pass_fn=lambda snap, t: pd.Series(True, index=snap.index), **kw)
        all_off = sa.run_strict(prices, fn, events, start, end, "event_two", "weekly",
                                pass_fn=lambda snap, t: pd.Series(False, index=snap.index), **kw)
        full = sa.run_strict(prices, fn, events, start, end, "event_two", "weekly", **kw)
        n_names = len(prices) - 1
        assert len(full["rebalances"]) > 3
        assert (all_on["rebalances"]["n_picks"] == n_names).all() and len(all_on["trades"]) > 0
        assert (all_off["rebalances"]["n_picks"] == 0).all() and len(all_off["trades"]) == 0   # never a trade
        assert (full["rebalances"]["n_picks"] <= n_names).all()
        reasons = set(full["trades"]["reason"])
        assert reasons <= {"entry"} | {r for r in reasons if " + " in r}   # buys are entries, sells are event pairs
