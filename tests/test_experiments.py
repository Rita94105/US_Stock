"""Panel (precomputed snapshots), regime lags, rebalance calendars and the experiment statistics."""
import math

import numpy as np
import pandas as pd
import pytest

import backtest as bt
from experiments import (Config, dm_excess_test, deflated_sharpe, pbo_cscv, one_factor_configs, factorial_configs,
                         strategy_configs, walk_forward, FOLDS)
from screener.indicators import IndicatorParams, volume_profile
from tests.conftest import make_bars, fred_series

P = IndicatorParams()


def synth(n=420, seed=3):
    rng = np.random.default_rng(seed)
    out = {}
    for i, tk in enumerate(["AAA", "BBB", "CCC", "DDD", "SPY"]):
        close = 100 + np.cumsum(rng.normal(0.15 + 0.05 * i, 1.0, n))
        out[tk] = make_bars(close, start="2023-06-01", volume=1e6 + rng.integers(-1e5, 1e5, n).astype(float))
    return out


class TestPanel:
    def test_volume_profile_np_matches_reference(self):
        rng = np.random.default_rng(5)
        df = synth()["AAA"]
        low, high, close, vol = (df[c].to_numpy(float) for c in ("Low", "High", "Close", "Volume"))
        typical = (low + high + close) / 3
        for i in (130, 200, 251, 300, 419):
            ref = volume_profile(df.iloc[:i + 1], P.vp_lookback, P.vp_bins)
            poc, val, vah = bt._volume_profile_np(low, high, typical, vol, max(0, i - P.vp_lookback + 1), i, P.vp_bins)
            assert (poc, val, vah) == pytest.approx((ref["poc"], ref["val"], ref["vah"]))

    def test_panel_equals_on_the_fly_snapshot(self):
        prices = synth()
        hist = pd.DataFrame({"ticker": ["AAA", "BBB", "CCC", "DDD"], "from": pd.Timestamp("2000-01-01"),
                             "to": pd.NaT, "sector": ["Tech", "Tech", "Health", "Health"]})
        start = prices["SPY"].index[300]
        panel = bt.build_panel(prices, hist, P, start)
        ind = {tk: bt.compute_daily_indicators(df, P) for tk, df in prices.items()}
        wk = {tk: bt.weekly_macd_above0_series(df["Close"], P) for tk, df in prices.items()}
        for d in (start, prices["SPY"].index[345], prices["SPY"].index[419]):
            ref = bt.snapshot_at(prices, ind, wk, {"AAA", "BBB", "CCC", "DDD"}, d, P, prices["SPY"]["Close"])
            got = panel.xs(d).sort_index()
            ref = ref.sort_index()
            assert list(got.index) == list(ref.index)
            for col in ref.columns:
                np.testing.assert_allclose(got[col].to_numpy(float), ref[col].to_numpy(float), atol=1e-9, equal_nan=True)

    def test_panel_fn_and_cache(self, tmp_path, monkeypatch):
        prices = synth()
        hist = pd.DataFrame({"ticker": list(prices)[:-1], "from": pd.Timestamp("2000-01-01"), "to": pd.NaT})
        monkeypatch.setattr(bt, "CACHE_DIR", tmp_path)
        start = prices["SPY"].index[380]
        panel = bt.load_or_build_panel(prices, hist, P, start)
        assert (tmp_path / f"panel_{bt.panel_fingerprint(P, start, prices)}.pkl").exists()
        fn = bt.make_snapshot_fn(panel)
        snap = fn(start, {"Tech"})
        assert (snap["sector_favor"] == 0.0).all()  # the test history has no sector column
        assert fn(prices["SPY"].index[10]) is None  # before the panel starts

    def test_rebalance_days(self):
        cal = pd.bdate_range("2026-01-01", "2026-03-31")
        w = bt.rebalance_days(cal, "weekly")
        assert all(d.dayofweek == 4 for d in w) and len(w) == 13
        assert len(bt.rebalance_days(cal, "biweekly")) == 7
        m = bt.rebalance_days(cal, "monthly")
        assert m == {pd.Timestamp(x) for x in ("2026-01-30", "2026-02-27", "2026-03-31")}
        with pytest.raises(ValueError):
            bt.rebalance_days(cal, "daily")


class TestRegime:
    def test_publication_lag(self, monkeypatch):
        # CPI jump on 2026-06-01 must be invisible until 45 days later
        months = pd.date_range("2024-01-01", "2026-12-01", freq="MS")
        cpi = pd.Series(300.0, index=months)
        cpi.loc["2026-06-01":] = 400.0
        spy = make_bars(np.linspace(100, 200, 700), start="2024-01-01")
        fn = bt.make_regime_fn({"SPY": spy}, {"CPIAUCSL": cpi}, pd.Series(dtype=float))
        before, after = fn(pd.Timestamp("2026-07-10")), fn(pd.Timestamp("2026-07-20"))
        assert before["stage"] == "衰退"          # inflation still seen as flat (no INDPRO -> growth down)
        assert after["stage"] == "停滯性通膨"      # 400/300 = +33% CPI is now known -> inflation up
        assert after["exposure"] == 0.6           # neutral verdict (SPY +1, CPI -1): midpoint of (0.5, 0.7)

    def test_wrap_regime_modes(self):
        base = lambda d: {"exposure": 0.6, "favor": {"Tech"}, "verdict": "中性", "stage": "衰退"}
        assert bt.wrap_regime(base, "none") is None
        assert bt.wrap_regime(base, "exposure")(0) == {"exposure": 0.6, "favor": {"Tech"}, "verdict": "中性",
                                                      "stage": "衰退", "use_sector": False}
        assert bt.wrap_regime(base, "sector")(0)["exposure"] is None
        assert bt.wrap_regime(base, "both")(0)["use_sector"] is True


class TestConfigs:
    def test_names_unique_and_modes(self):
        cfgs = one_factor_configs() + factorial_configs()
        assert len({c.name for c in cfgs}) == len(cfgs) == 29 + 54  # 29 one-factor + 3 x 2 x 3 x 3 factorial
        strategy = {c.name for c in strategy_configs()}
        assert len(strategy) == 26 and not any(n.startswith("fee_") for n in strategy)  # costs are not a choice
        base = Config().modes()
        assert Config(hard_off=("rsi_lt70",)).modes()["rsi_lt70"] == "不使用"
        assert Config(hard_to_score=("rsi_lt70",)).modes()["rsi_lt70"] == "計分"
        assert all(Config(all_score=True).modes()[k] == "計分" for k in ("rsi_lt70", "macd_trend"))
        assert all(v != "計分" for v in Config(no_score=True).modes().values())
        assert sum(c.name == "baseline" for c in cfgs) == 1

    def test_walk_forward_reconstruction(self, monkeypatch):
        """Synthetic run through the whole walk-forward path (monkeypatched folds for the data)."""
        monkeypatch.setattr("experiments.FOLDS", [("2024-01-01", "2024-12-31", "2025-06-30"),
                                                  ("2024-01-01", "2025-06-30", "2025-12-31")])
        from experiments import Runner
        prices = synth(700, seed=9)
        hist = pd.DataFrame({"ticker": list(prices)[:-1], "from": pd.Timestamp("2000-01-01"), "to": pd.NaT})
        panel = bt.build_panel(prices, hist, P, pd.Timestamp("2023-12-20"))
        runner = Runner(prices, hist, panel, None, "2024-01-01", "2025-12-31")
        wf = walk_forward(runner, [Config(), Config(name="top2", top_n=2), Config(name="monthly", rebalance="monthly")])
        assert len(wf["folds"]) == 2 and set(wf["folds"]["selected"]) <= {"baseline", "top2", "monthly"}
        assert wf["stitched"].index.is_monotonic_increasing
        assert wf["stitched"].index.min() > pd.Timestamp("2024-12-31")


class TestStatistics:
    def test_dm_positive_excess_is_significant(self):
        idx = pd.bdate_range("2025-01-01", periods=500)
        rng = np.random.default_rng(1)
        spy = pd.Series(rng.normal(0.0004, 0.01, 500), idx)
        strat = spy + 0.0015 + rng.normal(0, 0.002, 500)  # persistent positive excess
        out = dm_excess_test(strat, spy, n_boot=400)
        assert out["t"] > 3 and out["p_hac"] < 0.01 and out["p_boot"] < 0.05 and out["hac_lag"] == 5

    def test_dm_no_excess_not_significant(self):
        idx = pd.bdate_range("2025-01-01", periods=500)
        rng = np.random.default_rng(2)
        spy = pd.Series(rng.normal(0.0004, 0.01, 500), idx)
        strat = spy + rng.normal(0, 0.002, 500)
        out = dm_excess_test(strat, spy, n_boot=400)
        assert out["p_hac"] > 0.05 and out["p_boot"] > 0.05

    def test_dm_short_series(self):
        assert math.isnan(dm_excess_test(pd.Series([0.01, 0.02]), pd.Series([0.0, 0.0]))["t"])

    def test_deflated_sharpe(self):
        daily = 1.5 / math.sqrt(252)
        trials = [0.1 / math.sqrt(252)] * 50
        high = deflated_sharpe(daily, trials, 750, 0.0, 3.0)
        assert high["dsr"] > 0.95 and high["n_trials"] == 50
        # the same Sharpe among 50 widely spread trials is far less convincing
        spread = [x / math.sqrt(252) for x in np.linspace(-1.5, 1.6, 50)]
        low = deflated_sharpe(daily, spread, 750, 0.0, 3.0)
        assert low["dsr"] < high["dsr"] and low["sr0"] > high["sr0"]
        assert math.isnan(deflated_sharpe(daily, [daily], 750, 0.0, 3.0)["dsr"])

    def test_pbo_cscv(self):
        """An 'overfit' column that wins the first half and loses the second. Of the C(8,4) = 70
        symmetric splits it is chosen in exactly one (in-sample = the four first-half blocks) and
        then ranks last out of sample; in the complementary split the honest column is chosen and
        ranks last out of sample. PBO = 2/70."""
        T = 480
        noise = np.where(np.arange(T) % 2 == 0, 0.0001, -0.0001)[:, None]
        good = 0.0008 + noise
        overfit = np.concatenate([np.full((T // 2, 1), 0.004), np.full((T // 2, 1), -0.004)]) + noise
        out = pbo_cscv(pd.DataFrame(np.hstack([good, overfit]), columns=["good", "overfit"]), S=8)
        assert out["pbo"] == pytest.approx(2 / 70) and out["n_trials"] == 2 and out["n_splits"] == 70
        # a genuinely better strategy keeps winning out of sample
        rng = np.random.default_rng(3)
        noise = rng.normal(0, 0.004, (T, 20))
        R2 = pd.DataFrame(np.hstack([noise, noise[:, :1] + 0.002]), columns=[f"c{i}" for i in range(21)])
        assert pbo_cscv(R2, S=8)["pbo"] < 0.1
