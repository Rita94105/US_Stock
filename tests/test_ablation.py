"""Ablation / attribution helpers: gap decomposition, equal-weight benchmark, exit statistics and
the forward-return test of each hard condition."""
import numpy as np
import pandas as pd
import pytest

import ablation as ab
import backtest as bt
from screener.indicators import IndicatorParams
from tests.conftest import make_bars

P = IndicatorParams()


def fake_run(cagr, spy_cagr, expo_cagr):
    return {"metrics": {"strategy": {"cagr": cagr}, "spy_buy_hold": {"cagr": spy_cagr},
                        "spy_exposure_matched": {"cagr": expo_cagr}}}


class TestDecomposition:
    def test_parts_add_up_to_total(self):
        net, gross = fake_run(-0.10, 0.12, 0.10), fake_run(0.02, 0.12, 0.10)
        dec = ab.loss_decomposition(net, gross)
        g = dec["gap_log"]
        assert dec["total"] == pytest.approx(np.log(0.9) - np.log(1.12))
        assert g["cash_drag"] + g["stock_selection"] + g["trading_cost"] == pytest.approx(dec["total"])
        assert abs(dec["residual"]) < 1e-12
        assert g["cash_drag"] < 0 and g["stock_selection"] < 0 and g["trading_cost"] < 0
        assert sum(dec["share_of_gap"].values()) == pytest.approx(1.0)
        assert "cash_level" not in g            # no exposure series in these fake results

    def test_positive_parts_are_reported_too(self):
        # a strategy that beats SPY before costs: selection is positive, cost negative
        dec = ab.loss_decomposition(fake_run(0.15, 0.12, 0.12), fake_run(0.20, 0.12, 0.12))
        g = dec["gap_log"]
        assert g["stock_selection"] > 0 and g["trading_cost"] < 0 and g["cash_drag"] == pytest.approx(0.0)

    def test_cash_drag_splits_into_level_and_timing(self):
        """Cash held on the days SPY rises the most costs more than its average share suggests."""
        idx = pd.bdate_range("2025-01-01", periods=200)
        spy = pd.Series(np.where(np.arange(200) % 2 == 0, 1.0, 1.01), idx)     # up on even days only
        # fully invested on even days... no: in cash exactly on the days SPY rises
        expo = pd.Series(np.where(np.arange(200) % 2 == 0, 0.0, 1.0), idx)
        net = {**fake_run(-0.05, 0.01, 0.0), "spy": spy, "exposure": expo}
        gross = fake_run(-0.04, 0.01, 0.0)
        dec = ab.loss_decomposition(net, gross)
        g = dec["gap_log"]
        assert g["cash_level"] + g["cash_timing"] == pytest.approx(g["cash_drag"])
        assert g["cash_level"] < 0                      # 50% cash alone already costs half the rise
        assert g["cash_timing"] < 0                     # ... and holding it on the up days costs the rest


class TestEqualWeight:
    def test_known_values_and_membership(self):
        aaa = make_bars([100.0, 110.0, 121.0, 133.1])
        bbb = make_bars([50.0, 50.0, 55.0, 55.0])
        spy = make_bars([1.0, 1.0, 1.0, 1.0])
        prices = {"AAA": aaa, "BBB": bbb, "SPY": spy}
        cal = spy.index
        # BBB is only a member from the third day
        hist = pd.DataFrame({"ticker": ["AAA", "BBB"], "from": [pd.Timestamp("2000-01-01"), cal[2]],
                             "to": [pd.NaT, pd.NaT]})
        ew = ab.equal_weight_index(prices, hist, cal[0], cal[-1])
        assert len(ew) == 4 and ew.iloc[0] == pytest.approx(1.0)
        assert ew.iloc[1] == pytest.approx(1.10)          # only AAA (+10%)
        assert ew.iloc[2] == pytest.approx(1.10 * 1.10)   # AAA +10%, BBB +10% (joined today)
        assert ew.iloc[3] == pytest.approx(1.10 * 1.10 * 1.05)   # AAA +10%, BBB 0%

    def test_all_members_when_no_history(self):
        aaa = make_bars([100.0, 102.0, 101.0])
        spy = make_bars([1.0, 1.0, 1.0])
        ew = ab.equal_weight_index({"AAA": aaa, "SPY": spy}, None, spy.index[0], spy.index[-1])
        assert ew.tolist() == pytest.approx([1.0, 1.02, 1.01])

    def test_member_without_a_bar_that_day_is_carried(self):
        aaa = make_bars([100.0, 110.0, 120.0])
        bbb = make_bars([100.0, 100.0, 100.0])
        bbb = bbb.drop(bbb.index[1])
        spy = make_bars([1.0, 1.0, 1.0])
        ew = ab.equal_weight_index({"AAA": aaa, "BBB": bbb, "SPY": spy}, None, spy.index[0], spy.index[-1])
        # AAA +9.09% (120 / 110), BBB carried at 0% -> equal-weight mean
        assert ew.iloc[2] == pytest.approx(1.05 * (1 + (120 / 110 - 1) / 2))


class TestExits:
    def trades(self):
        d = lambda i: pd.Timestamp("2026-01-05") + pd.Timedelta(days=i)
        return pd.DataFrame([
            {"date": d(0), "ticker": "A", "side": "BUY", "shares": 1.0, "value": 100.0, "pnl": 0.0, "reason": "rebalance_in"},
            {"date": d(0), "ticker": "B", "side": "BUY", "shares": 1.0, "value": 100.0, "pnl": 0.0, "reason": "rebalance_in"},
            {"date": d(3), "ticker": "A", "side": "SELL", "shares": 1.0, "value": 99.0, "pnl": -1.0, "reason": "sell_signals"},
            {"date": d(10), "ticker": "B", "side": "BUY", "shares": 1.0, "value": 110.0, "pnl": 0.0, "reason": "rebalance_in"},
            {"date": d(15), "ticker": "B", "side": "SELL", "shares": 0.5, "value": 55.0, "pnl": 0.0, "reason": "rebalance_trim"},
            {"date": d(22), "ticker": "B", "side": "SELL", "shares": 1.5, "value": 168.0, "pnl": 3.0, "reason": "rebalance_out"},
        ])

    def test_table_and_holding_period(self):
        cal = pd.bdate_range("2026-01-05", "2026-01-30")
        table, overall = ab.exit_stats(self.trades(), cal)
        assert set(table.index) == {"sell_signals", "rebalance_out", "rebalance_trim"}
        r = table.loc["sell_signals"]
        assert r["n_sells"] == 1 and r["pnl"] == -1.0 and r["mean_pnl_pct"] == pytest.approx(-1 / 99)
        assert r["hold_days_mean"] == pytest.approx(3.0)
        # B was topped up on trading day 8 and trimmed on day 11; the holding period still counts
        # from the day the position was opened (day 0)
        pos = {d: i for i, d in enumerate(cal)}
        assert table.loc["rebalance_trim", "hold_days_mean"] == pytest.approx(pos[cal[0] + pd.Timedelta(days=15)])
        assert table.loc["rebalance_out", "hold_days_mean"] == pytest.approx(pos[cal[0] + pd.Timedelta(days=22)])
        assert table["share_of_sell_value"].sum() == pytest.approx(1.0)
        assert overall["n_buys"] == 3 and overall["n_sells"] == 3
        assert overall["hold_days_median"] == pytest.approx(pos[cal[0] + pd.Timedelta(days=15)])

    def test_empty(self):
        assert ab.exit_stats(pd.DataFrame(), pd.bdate_range("2026-01-05", periods=5))[0].empty


class TestConditionPower:
    def data(self):
        idx = pd.bdate_range("2026-01-02", periods=3)
        cols = ["a", "b", "c", "d"]
        # day 0: among the other-condition passers, passing k earns more
        met_a = pd.DataFrame([[1, 1, 0, 0], [1, 0, 1, 0], [0, 0, 0, 0]], idx, cols, dtype=bool)
        met_b = pd.DataFrame([[1, 1, 1, 1], [1, 1, 1, 1], [1, 1, 1, 1]], idx, cols, dtype=bool)
        ex = pd.DataFrame([[0.2, 0.4, -0.1, -0.3], [0.1, -0.1, 0.3, 0.0], [0.0, 0.0, 0.0, 0.0]], idx, cols)
        return met_a, met_b, ex

    def test_spread_within_others(self):
        met_a, met_b, ex = self.data()
        power, funnel = ab.condition_power({"a": met_a, "b": met_b}, {5: ex})
        ra = power[power["condition"] == "a"].iloc[0]
        # day 0: pass = a,b -> (0.2 + 0.4) / 2 ; fail = c,d -> (-0.1 - 0.3) / 2
        # day 1: pass = a,c -> (0.1 + 0.3) / 2 ; fail = b,d -> (-0.1 + 0.0) / 2
        d0, d1 = 0.3 - (-0.2), 0.2 - (-0.05)
        assert ra["spread"] == pytest.approx((d0 + d1) / 2)
        assert ra["excess_pass"] == pytest.approx((0.3 + 0.2) / 2)
        assert ra["excess_fail"] == pytest.approx((-0.2 - 0.05) / 2)
        assert ra["n_dates"] == 2                      # day 2 has no passer of condition a
        assert ra["t_stat"] == pytest.approx(0.375 / (np.std([0.5, 0.25], ddof=1) / np.sqrt(2)))
        # 2 of 4 on days 0 and 1; on day 2 nobody passes a
        assert ra["pass_rate_within_others"] == pytest.approx(1 / 3)
        rb = power[power["condition"] == "b"].iloc[0]
        assert np.isnan(rb["spread"])                  # nobody fails b, so nothing to compare
        # a & b: 2 names on days 0 and 1, none on day 2
        assert funnel.set_index("condition").loc["all_hard", "avg_passing"] == pytest.approx(4 / 3)

    def test_bucket_table(self):
        mask = np.array([[True, True, True, True]])
        values = np.array([[45.0, 65.0, 75.0, 90.0]])
        x = np.array([[0.0, 0.1, 0.2, 0.3]])
        t = ab.bucket_table(mask, values, x, ab.RSI_BINS).set_index("bucket")
        assert t.loc["[50, 60)", "share"] == 0.0 and np.isnan(t.loc["[50, 60)", "excess"])
        assert t.loc["[60, 70)", "excess"] == pytest.approx(0.1) and t.loc["[80, inf)", "share"] == pytest.approx(0.25)
        assert t["share"].sum() == pytest.approx(1.0)

    def test_forward_excess_subtracts_spy(self):
        idx = pd.bdate_range("2026-01-02", periods=4)
        close = pd.DataFrame({"a": [10.0, 11.0, 12.1, 13.31]}, idx)
        spy = pd.Series([100.0, 101.0, 102.01, 103.03], idx)
        ex = ab.forward_excess(close, spy, (1,))[1]
        assert ex["a"].iloc[0] == pytest.approx(0.1 - 0.01)
        assert np.isnan(ex["a"].iloc[-1])


class TestVariants:
    def test_table_keeps_integer_columns(self):
        df = pd.DataFrame({"year": [2021, 2022], "x": [0.5, -0.25]})
        text = ab._table(df, {"year": str, "x": ab._pct})
        assert "| 2021 | +50.0% |" in text and "2021.0" not in text

    def test_variant_labels(self):
        assert ab.variant_label("off_rsi_lt70") == "拿掉「RSI < 70」"
        assert ab.variant_label("score_aroon_up") == "「Aroon-Up > 70」改為計分"
        assert ab.variant_label("baseline") == "預設"
        assert ab.variant_label("something_else") == "something_else"

    def test_names_and_modes(self):
        from screener.screen import HARD, OFF
        v = ab.variants()
        names = [n for n, _ in v]
        assert len(names) == len(set(names)) == 2 + 2 * len(ab.HARD_KEYS) + 4
        assert "no_conditions_momentum" in names
        assert all(m == OFF for m in dict(v)["no_conditions_momentum"]["modes"].values())
        assert dict(v)["gross_no_cost"] == {"fee": 0.0, "slippage": 0.0}
        assert dict(v)["baseline"] == {}

    def test_run_variant_and_decomposition_on_engine_output(self):
        """End to end on synthetic data: the decomposition is exact on a real engine result."""
        from experiments import Config
        rng = np.random.default_rng(11)
        prices = {}
        for i, tk in enumerate(["AAA", "BBB", "CCC", "DDD", "EEE", "SPY"]):
            close = 100 + np.cumsum(rng.normal(0.2 + 0.05 * i, 1.0, 420))
            prices[tk] = make_bars(close, start="2023-06-01", volume=1e6 + rng.integers(-1e5, 1e5, 420).astype(float))
        panel = bt.build_panel(prices, None, P, pd.Timestamp("2024-06-03"))
        fn = bt.make_snapshot_fn(panel)
        start, end = prices["SPY"].index[300].date(), prices["SPY"].index[-1].date()
        net = ab.run_variant(prices, fn, start, end, top_n=2)
        gross = ab.run_variant(prices, fn, start, end, top_n=2, fee=0.0, slippage=0.0)
        mom = ab.run_variant(prices, fn, start, end, top_n=2, modes=Config(no_score=True).modes())
        assert len(net["trades"]) > 0 and net["equity"].iloc[-1] <= gross["equity"].iloc[-1] + 1e-12
        assert list(net["trades"]["ticker"]) == list(gross["trades"]["ticker"])
        dec = ab.loss_decomposition(net, gross)
        g = dec["gap_log"]
        assert abs(g["cash_drag"] + g["stock_selection"] + g["trading_cost"] - dec["total"]) < 1e-12
        assert dec["total"] < 0
        assert g["trading_cost"] < 0
        ew = ab.equal_weight_index(prices, None, start, end)
        assert len(ew) == len(net["equity"])
        assert mom["metrics"]["n_trades"] >= 0


class TestExitSignals:
    def test_counts_states_on_the_day_before_the_sale(self):
        idx = pd.bdate_range("2026-01-05", periods=4)
        row = dict(close=90.0, vp_poc=95.0, vp_val=93.0, vwma=100.0, sma=101.0, vol_ratio=0.5, rsi=40.0, mfi=60.0,
                   aroon_down=10.0, aroon_up=80.0, ema_mid_val=99.0, dif=1.0, dea=0.5, macd_death_5d=False)
        rows = []
        for d in idx:
            for tk in ("A", "B"):
                rows.append({"date": d, "ticker": tk, **row})
        panel = pd.DataFrame(rows).set_index(["date", "ticker"]).sort_index()
        trades = pd.DataFrame([{"date": idx[2], "ticker": "A", "side": "SELL", "reason": "sell_signals"},
                               {"date": idx[2], "ticker": "B", "side": "SELL", "reason": "rebalance_out"},
                               {"date": idx[3], "ticker": "Z", "side": "SELL", "reason": "sell_signals"}])
        from screener.advice import AdviceParams
        from screener.screen import Thresholds
        out = ab.exit_signal_counts(trades, panel, Thresholds(), AdviceParams(), idx)
        # close < VAL, close < VWMA with VWMA < SMA, close < EMA60 and RSI < 50 all hold
        assert out["state"].str.contains("RSI").any() and out["state"].str.contains("EMA60").any()
        assert (out["count"] == 1).all() and out["share_of_exits"].sum() == pytest.approx(4.0)
        assert out.attrs["n_exits"] == 1
        assert ab._state_label("收盤價跌破籌碼峰支撐（VAL 133.19）") == "收盤價跌破籌碼峰支撐"
        assert ab._state_label("RSI 跌破 50（多頭轉弱）") == "RSI 跌破 50（多頭轉弱）"
        empty = ab.exit_signal_counts(trades.iloc[:0], panel, Thresholds(), AdviceParams(), idx)
        assert empty.empty
