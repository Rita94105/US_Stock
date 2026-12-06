"""Backtest engine tests: causality (no look-ahead in the data path), accounting
(fees/slippage), determinism, metrics."""
import numpy as np
import pandas as pd
import pytest

from backtest import compute_metrics, run_backtest, snapshot_at, default_modes
from screener.backtest_data import BENCHMARK
from screener.indicators import IndicatorParams, compute_daily_indicators, weekly_macd_above0_series
from tests.conftest import make_bars

P = IndicatorParams()


def synth_prices(n=300, seed=1):
    rng = np.random.default_rng(seed)
    out = {}
    for i, tk in enumerate(["AAA", "BBB", "CCC", BENCHMARK]):
        close = 100 + np.cumsum(rng.normal(0.2 + 0.1 * i, 1.0, n))
        out[tk] = make_bars(close, volume=1e6 + rng.integers(-1e5, 1e5, n).astype(float))
    return out


def synth_hist(tickers, start="2000-01-01", end=None):
    # end=None -> NaT = "still a member" (pandas datetime64 max is ~2262, so no 2999)
    return pd.DataFrame({"ticker": tickers,
                         "from": pd.to_datetime([start] * len(tickers)),
                         "to": [pd.NaT] * len(tickers) if end is None else pd.to_datetime([end] * len(tickers))})


class TestCausality:
    def test_daily_indicators_full_equals_truncated(self):
        """The core no-look-ahead property: computing daily indicators on full history and
        slicing at t must equal computing on data truncated at t."""
        prices = synth_prices()
        df = prices["AAA"]
        t0 = df.index[200]
        full = compute_daily_indicators(df, P)
        trunc = compute_daily_indicators(df.loc[:t0], P)
        pd.testing.assert_series_equal(full.loc[t0], trunc.iloc[-1],
                                       check_names=False, check_dtype=False)

    def test_weekly_series_only_uses_complete_weeks(self):
        prices = synth_prices()
        df = prices["AAA"]
        t0 = df.index[200]  # any day
        full_w = weekly_macd_above0_series(df["Close"], P)
        trunc_w = weekly_macd_above0_series(df.loc[:t0, "Close"], P)
        # value visible at t0 = last week-ending Friday <= t0, identical in both
        assert bool(full_w.loc[:t0].iloc[-1]) == bool(trunc_w.iloc[-1])

    def test_snapshot_at_ignores_future_spike(self):
        prices = synth_prices()
        ind = {tk: compute_daily_indicators(df, P) for tk, df in prices.items()}
        wk = {tk: weekly_macd_above0_series(df["Close"], P) for tk, df in prices.items()}
        hist = synth_hist(list(prices))
        members = set(prices)
        t0 = prices[BENCHMARK].index[250]
        s1 = snapshot_at(prices, ind, wk, members, t0, P, prices[BENCHMARK]["Close"])
        # now spike everything AFTER t0; snapshot at t0 must not change
        spiked = {tk: df.copy() for tk, df in prices.items()}
        for tk in spiked:
            mask = spiked[tk].index > t0
            spiked[tk].loc[mask, ["Open", "High", "Low", "Close"]] *= 10
        s2 = snapshot_at(spiked, ind, wk, members, t0, P, spiked[BENCHMARK]["Close"])
        pd.testing.assert_frame_equal(s1, s2)


class TestRunBacktest:
    def setup_method(self):
        self.prices = synth_prices()
        self.hist = synth_hist(list(self.prices))

    def test_runs_and_records(self):
        res = run_backtest(self.prices, self.hist, self.prices[BENCHMARK].index[150].date(),
                           self.prices[BENCHMARK].index[-1].date(), top_n=2)
        eq, spy, trades, m = res["equity"], res["spy"], res["trades"], res["metrics"]
        assert len(eq) > 50 and eq.iloc[0] == pytest.approx(1.0)
        assert (eq > 0).all()
        assert set(m) >= {"strategy", "spy_buy_hold", "spy_exposure_matched", "n_trades", "win_rate",
                          "profit_factor", "turnover_per_year", "avg_exposure", "avg_picks", "avg_overlap"}
        assert set(m["strategy"]) >= {"total_return", "cagr", "ann_vol", "sharpe", "max_drawdown"}
        assert 0.0 <= m["avg_exposure"] <= 1.0 and 0.0 <= m["avg_overlap"] <= 1.0
        # every trade has full accounting fields
        assert {"date", "ticker", "side", "shares", "price", "value", "pnl", "reason"} <= set(trades.columns)

    def test_sizing_uses_previous_close(self):
        """Regression: rebalance sizes must come from the PREVIOUS day's close (known at the
        open), never from the execution day's close. Rebuilt from the trade record."""
        P = self.prices
        cal = P["SPY"].index
        start, end = cal[150].date(), cal[-1].date()
        res = run_backtest(P, self.hist, start, end, top_n=2)
        n_picks = {r["date"]: r["n_picks"] for _, r in res["rebalances"].iterrows()}

        def close_before(tk, d):
            return float(P[tk]["Close"].loc[:d - pd.Timedelta(days=1)].iloc[-1])

        def open_on(tk, d):
            return float(P[tk]["Open"].loc[d])

        cash, sh, checked, differs = 1.0, {}, 0, 0
        for d, day in res["trades"].groupby("date", sort=True):
            # engine order within a day: signal / rebalance-out sells -> size from the previous
            # close -> buys and trims. So rebuild the state right after the pre-sizing sells.
            c0, s0 = cash, dict(sh)
            for t in day[~day["reason"].isin(["rebalance_trim", "rebalance_in"]) & (day["side"] == "SELL")].itertuples():
                c0 += t.value
                s0[t.ticker] = s0.get(t.ticker, 0.0) - t.shares
            n = n_picks.get(cal[cal.get_loc(d) - 1])
            eq_prev = c0 + sum(s * close_before(k, d) for k, s in s0.items())
            eq_same = c0 + sum(s * float(P[k]["Close"].loc[:d].iloc[-1]) for k, s in s0.items())
            for t in day[day["reason"] == "rebalance_in"].itertuples():
                cur = s0.get(t.ticker, 0.0) * open_on(t.ticker, d)
                assert t.value == pytest.approx(eq_prev / n - cur, rel=1e-6, abs=1e-12)
                differs += abs(t.value - (eq_same / n - cur)) > 1e-9
                checked += 1
            for t in day.itertuples():
                cash += t.value if t.side == "SELL" else -t.value
                sh[t.ticker] = sh.get(t.ticker, 0.0) + (t.shares if t.side == "BUY" else -t.shares)
        assert checked >= 3 and differs > 0  # the two sizing rules really diverge on this data

    def test_fees_reduce_returns(self):
        start, end = self.prices[BENCHMARK].index[150].date(), self.prices[BENCHMARK].index[-1].date()
        r0 = run_backtest(self.prices, self.hist, start, end, top_n=2, fee=0.0, slippage=0.0)
        r1 = run_backtest(self.prices, self.hist, start, end, top_n=2, fee=0.01, slippage=0.01)
        assert r1["equity"].iloc[-1] <= r0["equity"].iloc[-1] + 1e-12

    def test_deterministic(self):
        start, end = self.prices[BENCHMARK].index[150].date(), self.prices[BENCHMARK].index[-1].date()
        a = run_backtest(self.prices, self.hist, start, end, top_n=2)
        b = run_backtest(self.prices, self.hist, start, end, top_n=2)
        pd.testing.assert_series_equal(a["equity"], b["equity"])
        pd.testing.assert_frame_equal(a["trades"], b["trades"])

    def test_point_in_time_universe(self):
        # BBB only joins the universe halfway through; before that it must not be picked
        hist = synth_hist(list(self.prices))
        mid = self.prices[BENCHMARK].index[200]
        hist.loc[hist["ticker"] == "BBB", "from"] = mid
        res = run_backtest(self.prices, hist, self.prices[BENCHMARK].index[150].date(),
                           self.prices[BENCHMARK].index[-1].date(), top_n=3)
        early = res["trades"][(res["trades"]["ticker"] == "BBB") & (res["trades"]["date"] < mid)]
        assert early.empty


class TestMetrics:
    def test_flat_equity(self):
        eq = pd.Series(1.0, index=pd.bdate_range("2026-01-01", periods=100))
        spy = eq.copy()
        m = compute_metrics(eq, spy, [])
        assert m["strategy"]["total_return"] == 0.0
        assert m["strategy"]["max_drawdown"] == 0.0
        assert m["strategy"]["sharpe"] != m["strategy"]["sharpe"]  # NaN when vol == 0

    def test_known_returns(self):
        # +1% every day for 252 days -> total ~ e^... just check signs and rough magnitude
        eq = pd.Series(np.cumprod(np.full(252, 1.01)), index=pd.bdate_range("2025-01-01", periods=252))
        eq = eq / eq.iloc[0]
        spy = pd.Series(1.0, index=eq.index)
        m = compute_metrics(eq, spy, [{"side": "SELL", "value": 1, "pnl": 0.5}, {"side": "SELL", "value": 1, "pnl": -0.2}])
        assert m["strategy"]["total_return"] == pytest.approx(1.01 ** 251 - 1, rel=1e-9)  # normalized by first value
        assert m["win_rate"] == 0.5 and m["profit_factor"] == pytest.approx(0.5 / 0.2)
