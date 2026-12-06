"""SCR-xx: screener/screen.py — modes, score aggregation, funnel, alternates, sorting,
per-condition truth tables with boundary values (equality does NOT pass strict > / <)."""
import numpy as np
import pandas as pd
import pytest

from screener.screen import (CONDITIONS, CONDITION_BY_KEY, DEFAULT_WEIGHTS, GROUPS, HARD, OFF, SCORE,
                              Thresholds, checklist, fundamentals_available, run_screen)
from tests.conftest import make_snapshot

T = Thresholds()


def all_modes(mode):
    return {c.key: mode for c in CONDITIONS}


def weights(**kw):
    w = dict(DEFAULT_WEIGHTS)
    w.update(kw)
    return w


def one_row(**overrides):
    return make_snapshot({"X": overrides})


def met_of(key, snap, t=T):
    return CONDITION_BY_KEY[key].met(snap, t).iloc[0]


class TestModes:
    def test_hard_filter(self, good_snapshot):
        snap = good_snapshot.copy()
        snap.loc["BAD", :] = snap.loc["AAA"]
        snap.loc["BAD", "aroon_up"] = 60.0  # fails the hard condition aroon_up > 70
        out = run_screen(snap, all_modes(SCORE) | {c.key: HARD for c in CONDITIONS if c.default == HARD},
                         weights(), T, top_n=15)
        assert out["all"]["passed"].to_dict() == {"AAA": True, "BAD": False, "BBB": True, "CCC": True}
        assert "BAD" not in out["picked"].index

    def test_score_aggregation_formula(self, good_snapshot):
        """SCR-02: score = sum_g(mean(met in group) * weight_g) / sum(weight_g) * 100."""
        snap = good_snapshot.copy()
        snap.loc["WEAK", :] = snap.loc["AAA"]
        snap.loc["WEAK", ["rsi", "mfi", "aroon_up"] ] = [40.0, 30.0, 20.0]
        modes, w = all_modes(SCORE), weights()
        out = run_screen(snap, modes, w, T)
        met = pd.DataFrame({c.key: c.met(snap, T) for c in CONDITIONS})
        for tk in snap.index:
            total_w, acc = 0.0, 0.0
            for g in GROUPS:
                keys = [c.key for c in CONDITIONS if c.group == g and modes[c.key] == SCORE]
                if keys and w[g] > 0:
                    acc += met.loc[tk, keys].mean() * w[g]
                    total_w += w[g]
            assert out["all"].loc[tk, "score"] == pytest.approx(acc / total_w * 100)

    def test_off_mode_ignored(self, good_snapshot):
        modes = all_modes(OFF)
        out = run_screen(good_snapshot, modes, weights(), T)
        assert out["hard_keys"] == [] and out["score_keys"] == []
        assert bool(out["all"]["passed"].all())
        assert np.isnan(out["all"]["score"]).all()

    def test_zero_weight_group_excluded(self, good_snapshot):
        out = run_screen(good_snapshot, all_modes(SCORE), weights(**{g: 0 for g in GROUPS}), T)
        assert np.isnan(out["all"]["score"]).all()  # SCR-05: no weighted group -> NaN, sorted last

    def test_fundamentals_missing_auto_off(self, good_snapshot):
        snap = good_snapshot.drop(columns=["roe", "eps_growth", "peg", "trailing_eps", "debt_to_fcf", "debt_to_equity"])
        assert not fundamentals_available(snap)
        out = run_screen(snap, all_modes(SCORE), weights(), T)
        assert not out["fundamentals_used"]
        assert all(out["effective_modes"][c.key] == OFF for c in CONDITIONS if c.group == "財務")

    def test_macro_missing_auto_off(self, good_snapshot):
        snap = good_snapshot.drop(columns=["sector_favor"])
        out = run_screen(snap, all_modes(SCORE), weights(), T)
        assert all(out["effective_modes"][c.key] == OFF for c in CONDITIONS if c.group == "總體")

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            run_screen(pd.DataFrame(), all_modes(SCORE), weights(), T)


class TestFunnelAlternatesSorting:
    def test_funnel_and_alternates(self, good_snapshot):
        snap = good_snapshot.copy()
        snap.loc["NEAR", :] = snap.loc["AAA"]
        snap.loc["NEAR", "rsi"] = 75.0        # misses exactly one hard condition (rsi_lt70)
        snap.loc["FAR", :] = snap.loc["AAA"]
        snap.loc["FAR", ["rsi", "mfi"]] = [75.0, 40.0]  # misses two
        modes = all_modes(OFF) | {c.key: HARD for c in CONDITIONS if c.default == HARD}
        out = run_screen(snap, modes, weights(), T, top_n=15)
        hard_keys = out["hard_keys"]
        remaining = pd.Series(True, index=snap.index)
        expected_counts = []
        for c in CONDITIONS:
            if c.key in hard_keys:
                remaining = remaining & c.met(snap, T)
                expected_counts.append(int(remaining.sum()))
        assert [n for _, n in out["funnel"]] == expected_counts
        assert [c.key for c, _ in out["funnel"]] == hard_keys
        assert "NEAR" in out["alternates"].index and "FAR" not in out["alternates"].index
        assert out["alternates"]["hard_met"].iloc[0] == out["all"]["hard_total"].iloc[0] - 1

    def test_sorting_and_top_n(self):
        rows = {f"T{i}": {"rs_3m": 0.01 * i, "rsi": 60.0 - i} for i in range(6)}  # T5 has lowest rsi score
        snap = make_snapshot(rows)
        modes = all_modes(SCORE)
        out = run_screen(snap, modes, weights(), T, top_n=2)
        assert len(out["picked"]) == 2
        assert list(out["picked"]["rank"]) == [1, 2]
        scores = out["all"]["score"]
        assert scores.iloc[0] >= scores.iloc[1]  # sorted by score desc
        assert set(out["picked"].index) == set(out["all"].sort_values("score", ascending=False).index[:2])

    def test_checklist(self, good_snapshot):
        out = run_screen(good_snapshot, all_modes(SCORE), weights(), T)
        cl = checklist(out, "AAA", T)
        assert list(cl.columns) == ["類別", "條件", "目前數值", "模式", "達成"]
        assert set(cl["達成"]) <= {"✓", "✗"}
        assert (cl["達成"] == "✓").all()  # GOOD_ROW passes everything


class TestConditionBoundaries:
    """SCR-12~21: lock the exact boundary semantics of every condition."""

    @pytest.mark.parametrize("key,overrides,expected", [
        ("macd_trend", {}, True),
        ("macd_trend", {"dif": 0.4, "dea": 0.5}, False),      # DIF must exceed DEA
        ("macd_trend", {"dif": -1.0}, False),                  # must be above 0
        ("macd_above0", {"dif": 1.0, "dea": 0.0}, False),      # DEA must be > 0 strictly
        ("close_gt_vwma", {"close": 100.0, "vwma": 100.0}, False),   # equality does not pass
        ("close_gt_vwma", {"close": 100.01, "vwma": 100.0}, True),
        ("vwma_gt_sma", {"vwma": 100.0, "sma": 100.0}, False),
        ("mfi_gt50", {"mfi": 50.0}, False),                    # strict >
        ("mfi_gt50", {"mfi": 50.1}, True),
        ("mfi_lt70", {"mfi": 70.0}, False),                    # strict <
        ("aroon_up", {"aroon_up": 70.0}, False),               # strict >
        ("aroon_up", {"aroon_up": 70.1}, True),
        ("aroon_down", {"aroon_down": 30.0}, False),           # strict <
        ("rsi_gt50", {"rsi": 50.0}, False),
        ("rsi_lt70", {"rsi": 70.0}, False),                    # strict <
        ("rsi_lt70", {"rsi": 69.9}, True),
        ("kdj_above50", {"kdj_k": 50.0, "kdj_d": 60.0}, False),
        ("kdj_above50", {"kdj_k": 60.0, "kdj_d": 50.0}, False),
        ("coppock_gt0", {"coppock": 0.0}, False),
        ("coppock_gt0", {"coppock": 0.1}, True),
        ("rs_outperform", {"rs_3m": 0.0}, False),
        ("rs_outperform", {"rs_3m": 0.01}, True),
        ("sector_favor", {"sector_favor": 1.0}, True),
        ("sector_favor", {"sector_favor": 0.0}, False),
        ("above_support", {"close": 90.0, "vp_val": 90.0}, False),   # strict > VAL
        ("above_support", {"close": 90.01, "vp_val": 90.0}, True),
        ("roe_min", {"roe": 0.15}, True),                      # >= passes at equality
        ("roe_min", {"roe": 0.1499}, False),
        ("growth_range", {"eps_growth": 15.0}, True),
        ("growth_range", {"eps_growth": 14.9}, False),
        ("peg_max", {"peg": 0.8, "eps_growth": 10.0, "trailing_eps": 5.0}, True),   # <= passes
        ("peg_max", {"peg": 0.81, "eps_growth": 10.0, "trailing_eps": 5.0}, False),
        ("peg_max", {"peg": 0.5, "eps_growth": 10.0, "trailing_eps": 1.0}, False),  # EPS base too low
        ("peg_max", {"peg": 0.5, "eps_growth": -5.0, "trailing_eps": 5.0}, False),  # growth must be > 0
        ("debt_fcf", {"debt_to_fcf": 3.0}, True),
        ("debt_fcf", {"debt_to_fcf": 3.1}, False),
        ("debt_equity", {"debt_to_equity": 0.5}, True),
        ("debt_equity", {"debt_to_equity": 0.51}, False),
    ])
    def test_boundary(self, key, overrides, expected):
        assert bool(met_of(key, one_row(**overrides))) is expected

    def test_growth_max_upper_bound(self):
        t = Thresholds(growth_max=30.0)
        assert bool(met_of("growth_range", one_row(eps_growth=31.0), t)) is False
        assert bool(met_of("growth_range", one_row(eps_growth=30.0), t)) is True
        t_none = Thresholds(growth_max=None)
        assert bool(met_of("growth_range", one_row(eps_growth=500.0), t_none)) is True

    def test_support_poc_vs_val(self):
        snap = one_row(close=100.0, vp_poc=105.0, vp_val=90.0)
        assert bool(CONDITION_BY_KEY["above_support"].met(snap, Thresholds(support="VAL")).iloc[0]) is True
        assert bool(CONDITION_BY_KEY["above_support"].met(snap, Thresholds(support="POC")).iloc[0]) is False

    def test_threshold_override_changes_result(self):
        t = Thresholds(rsi_high=80.0)
        assert bool(met_of("rsi_lt70", one_row(rsi=75.0), t)) is True
        assert bool(met_of("rsi_lt70", one_row(rsi=75.0))) is False  # default 70
