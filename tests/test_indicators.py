"""IND-xx: screener/indicators.py — reference-implementation cross-checks, hand-calculated
values, boundary cases, volume profile, build_snapshot."""
import numpy as np
import pandas as pd
import pytest

from screener.indicators import IndicatorParams, build_snapshot, compute_indicators, volume_profile, _wilder_rsi, _ema
from tests import refimpl as ref

P = IndicatorParams()


def close_of(df):
    return df["Close"].to_numpy()


def assert_close(actual: pd.Series, expected: np.ndarray, atol=1e-8):
    np.testing.assert_allclose(actual.to_numpy(), expected, atol=atol, equal_nan=True)


# ---------------------------------------------------------------- A1: vs independent reference implementation
class TestAgainstReference:
    def test_macd(self, trend_bars):
        ind = compute_indicators(trend_bars, P)
        dif, dea = ref.ref_macd(close_of(trend_bars), P.macd_fast, P.macd_slow, P.macd_signal)
        assert_close(ind["dif"], dif)
        assert_close(ind["dea"], dea)

    def test_rsi_wilder(self, trend_bars):
        ind = compute_indicators(trend_bars, P)
        assert_close(ind["rsi"], ref.ref_rsi_wilder(close_of(trend_bars), P.rsi_period))

    def test_mfi(self, trend_bars):
        ind = compute_indicators(trend_bars, P)
        exp = ref.ref_mfi(trend_bars["High"], trend_bars["Low"], trend_bars["Close"], trend_bars["Volume"], P.mfi_period)
        assert_close(ind["mfi"], exp, atol=1e-6)

    def test_kdj(self, trend_bars):
        ind = compute_indicators(trend_bars, P)
        k, d, _ = ref.ref_kdj(trend_bars["High"], trend_bars["Low"], trend_bars["Close"], P.kdj_period)
        assert_close(ind["kdj_k"], k, atol=1e-8)
        assert_close(ind["kdj_d"], d, atol=1e-8)

    def test_aroon_standard_definition(self, trend_bars):
        """StockCharts Aroon: new high today -> Aroon-Up = 100. (Regression test for the inverted formula.)"""
        ind = compute_indicators(trend_bars, P)
        up, down = ref.ref_aroon(trend_bars["High"], trend_bars["Low"], P.aroon_period)
        assert_close(ind["aroon_up"], up, atol=1e-8)
        assert_close(ind["aroon_down"], down, atol=1e-8)

    def test_ao(self, trend_bars):
        ind = compute_indicators(trend_bars, P)
        assert_close(ind["ao"], ref.ref_ao(trend_bars["High"], trend_bars["Low"], P.ao_fast, P.ao_slow))

    def test_coppock(self, trend_bars):
        ind = compute_indicators(trend_bars, P)
        exp = ref.ref_coppock(close_of(trend_bars), P.coppock_roc_short, P.coppock_roc_long, P.coppock_wma)
        assert_close(ind["coppock"], exp, atol=1e-8)

    def test_ema_and_vwma(self, trend_bars):
        ind = compute_indicators(trend_bars, P)
        c = close_of(trend_bars)
        assert_close(ind["ema_short"], ref.ref_ema_span(c, P.ema_short))
        assert_close(ind["ema_mid"], ref.ref_ema_span(c, P.ema_mid))
        assert_close(ind["ema_long"], ref.ref_ema_span(c, P.ema_long))
        assert_close(ind["vwma"], ref.ref_vwma(c, trend_bars["Volume"].to_numpy(), P.vwma_period), atol=1e-8)
        assert_close(ind["sma"], ref.ref_sma(c, P.vwma_period))

    def test_atr_is_sma_not_wilder(self, trend_bars):
        """IND-10: locks current behavior — ATR is a simple rolling mean of TR (differs from Wilder ATR)."""
        ind = compute_indicators(trend_bars, P)
        exp = ref.ref_atr_sma(trend_bars["High"], trend_bars["Low"], trend_bars["Close"], 14)
        assert_close(ind["atr14"], exp, atol=1e-10)


# ---------------------------------------------------------------- A2: hand-calculated values
class TestHandCalculated:
    def test_ema_three_values(self):
        # _ema([1,2,3], span=2): alpha=2/3 -> 1, 5/3, 23/9
        assert _ema(pd.Series([1.0, 2.0, 3.0]), 2).tolist() == pytest.approx([1.0, 5 / 3, 23 / 9])

    def test_rsi_three_values(self):
        # closes 100,101,100 with n=2: gain=[_,1,0.5], loss=[_,0,0.5] -> RSI = 50
        rsi = _wilder_rsi(pd.Series([100.0, 101.0, 100.0]), 2)
        assert rsi.iloc[-1] == pytest.approx(50.0)

    def test_rsi_all_gains_is_100(self, linear_bars):
        ind = compute_indicators(linear_bars, P)
        assert ind["rsi"].iloc[-1] == pytest.approx(100.0)

    def test_vwma_constant_volume_is_sma(self, linear_bars):
        # constant volume -> VWMA20 == SMA20 of close
        ind = compute_indicators(linear_bars, P)
        assert ind["vwma"].iloc[-1] == pytest.approx(np.mean(np.arange(110.0, 130.0)))
        assert ind["vwma"].iloc[-1] == pytest.approx(ind["sma"].iloc[-1])

    def test_zigzag_rsi_near_50(self, zigzag_bars):
        ind = compute_indicators(zigzag_bars, P)
        assert 45.0 < ind["rsi"].iloc[-1] < 55.0  # symmetric gains/losses settle near 50


# ---------------------------------------------------------------- A3: boundary / edge cases
class TestEdgeCases:
    def test_flat_bars_no_crash_all_nan(self, flat_bars):
        ind = compute_indicators(flat_bars, P)
        last = ind.iloc[-1]
        assert np.isnan(last["rsi"]) and np.isnan(last["mfi"])
        assert last["kdj_k"] == pytest.approx(50.0)  # flat close sits mid-range (spread 0.5)
        assert last["atr14"] == pytest.approx(1.0)   # TR = High - Low = 2 * spread
        assert last["vwma"] == 50.0

    def test_zero_range_bars_kdj_nan(self):
        from tests.conftest import make_bars
        df = make_bars([50.0] * 60, spread=0.0)  # High == Low == Close -> RSV denominator 0
        ind = compute_indicators(df, P)
        assert np.isnan(ind["kdj_k"].iloc[-1])
        assert ind["atr14"].iloc[-1] == 0.0

    def test_uptrend_aroon_100_0(self, up_limit_bars):
        ind = compute_indicators(up_limit_bars, P)
        assert ind["aroon_up"].iloc[-1] == pytest.approx(100.0)
        assert ind["aroon_down"].iloc[-1] == pytest.approx(0.0)

    def test_downtrend_aroon_0_100(self, down_limit_bars):
        ind = compute_indicators(down_limit_bars, P)
        assert ind["aroon_up"].iloc[-1] == pytest.approx(0.0)
        assert ind["aroon_down"].iloc[-1] == pytest.approx(100.0)

    def test_uptrend_mfi_nan_when_no_down_days(self, up_limit_bars):
        """IND-15: locks current behavior — neg_flow = 0 -> NaN (not 100)."""
        ind = compute_indicators(up_limit_bars, P)
        assert np.isnan(ind["mfi"].iloc[-1])

    def test_zero_volume(self, trend_bars):
        df = trend_bars.copy()
        df["Volume"] = 0.0
        ind = compute_indicators(df, P)
        assert np.isnan(ind["vol_ratio"].iloc[-1])
        assert np.isnan(ind["vwma"].iloc[-1])  # volume sum 0 -> NaN guard
        assert np.isnan(ind["mfi"].iloc[-1])

    def test_sma200_nan_prefix(self, trend_bars):
        ind = compute_indicators(trend_bars, P)
        assert ind["sma200"].iloc[:199].isna().all()
        assert pd.notna(ind["sma200"].iloc[199])

    def test_macd_cross_flags_last_5_days(self, trend_bars):
        """IND-20: a cross on day t flags macd_*_5d for the following 5 days (rolling(5) needs 5
        observations, so a cross before index 4 starts flagging at index 4)."""
        ind = compute_indicators(trend_bars, P)
        dif, dea = ind["dif"], ind["dea"]
        gold = (dif > dea) & (dif.shift(1) <= dea.shift(1))
        death = (dif < dea) & (dif.shift(1) >= dea.shift(1))
        for flag, crosses in (("macd_gold_5d", gold), ("macd_death_5d", death)):
            cross_idx = set(np.where(crosses.to_numpy())[0])
            for t in cross_idx:
                lo = max(t, 4)  # rolling(5).sum() first valid at index 4
                assert ind[flag].iloc[lo:t + 5].all()
                # the flag must drop only once no cross remains inside the 5-day window
                if t + 5 < len(ind) and not (cross_idx & set(range(t + 1, t + 6))):
                    assert not ind[flag].iloc[t + 5]

    def test_ao_rising_and_ema_align_definitions(self, up_limit_bars):
        ind = compute_indicators(up_limit_bars, P)
        last = ind.iloc[-1]
        assert bool(last["ao_rising"]) == bool(last["ao"] > 0 and last["ao"] > ind["ao"].iloc[-2])
        assert bool(last["ema_align"]) == bool(
            last["close"] > last["ema_short"] and last["ema_short"] > last["ema_mid"] and last["ema_mid"] > last["ema_long"])

    def test_weekly_macd_only_changes_on_fridays(self, trend_bars):
        """IND-23: wk_macd_above0 is ffilled from Friday-dated weekly bars, so the daily value
        may only change on a Friday."""
        ind = compute_indicators(trend_bars, P)
        prev = ind["wk_macd_above0"].shift(1)
        changed = ind["wk_macd_above0"].ne(prev) & prev.notna()  # ignore the initial NaN -> False
        change_days = ind.index[changed.to_numpy()]
        assert len(change_days) > 0
        assert all(d.weekday() == 4 for d in change_days)

    def test_weekly_resample_uses_partial_week_midweek(self, trend_bars):
        """IND-24 (look-ahead documentation): if run on a Wednesday, resample('W-FRI') already
        contains a bar for the unfinished week, valued at Wednesday's close. Backtests must
        therefore run the screen only on Fridays (or use completed weeks only)."""
        wed = trend_bars.index[trend_bars.index.weekday == 2][-1]  # a Wednesday
        sub = trend_bars.loc[:wed]
        weekly_close = sub["Close"].resample("W-FRI").last().dropna()
        assert weekly_close.index[-1] > wed            # labelled with the coming Friday
        assert weekly_close.iloc[-1] == sub["Close"].iloc[-1]  # but only contains data up to Wednesday


# ---------------------------------------------------------------- A4: volume_profile / build_snapshot
class TestVolumeProfile:
    def test_poc_val_vah_order_and_coverage(self, trend_bars):
        vp = volume_profile(trend_bars, 252, 50)
        assert vp["val"] <= vp["poc"] <= vp["vah"]
        in_area = vp["volume"][(vp["price"] >= vp["val"]) & (vp["price"] <= vp["vah"])].sum()
        assert in_area >= 0.7 * vp["volume"].sum() - 1e-6
        poc_bin = int(np.argmax(vp["volume"]))
        assert vp["poc"] == vp["price"][poc_bin]

    def test_degenerate_flat_prices(self):
        df = pd.DataFrame({"High": [50.0] * 10, "Low": [50.0] * 10, "Close": [50.0] * 10, "Volume": [1.0] * 10},
                          index=pd.bdate_range("2026-01-01", periods=10))
        vp = volume_profile(df, 252, 50)
        assert vp["poc"] == 50.0 and vp["val"] == 50.0 and vp["vah"] == 50.0

    def test_lookback_longer_than_data(self, short_bars):
        vp = volume_profile(short_bars, 252, 50)  # must not crash; uses all 30 bars
        assert len(vp["volume"]) == 50


class TestBuildSnapshot:
    def test_columns_and_values(self, trend_bars, spy_df):
        from tests.conftest import make_bars
        prices = {"AAA": trend_bars, "BBB": make_bars(np.arange(100.0, 400.0)), "SPY": spy_df}
        snap = build_snapshot(prices, P, spy=prices["SPY"])
        expected_cols = {"close", "dif", "dea", "wk_macd_above0", "vwma", "sma", "mfi", "rsi", "kdj_k", "kdj_d",
                         "aroon_up", "aroon_down", "ao", "ao_rising", "coppock", "ema_align", "vp_poc", "vp_vah",
                         "vp_val", "ema_short_val", "ema_mid_val", "atr14", "vol_ratio", "macd_gold_5d",
                         "macd_death_5d", "above_sma200", "ret_3m", "rs_3m", "rs_rank"}
        assert expected_cols <= set(snap.columns)
        assert set(snap.index) == {"AAA", "BBB", "SPY"}
        # ret_3m hand check
        for tk in ("AAA", "BBB"):
            df = prices[tk]
            assert snap.loc[tk, "ret_3m"] == pytest.approx(df["Close"].iloc[-1] / df["Close"].iloc[-1 - P.rs_lookback] - 1)

    def test_rs_3m_relative_to_spy(self, trend_bars, spy_df):
        prices = {"AAA": trend_bars, "SPY": spy_df}
        snap = build_snapshot(prices, P, spy=prices["SPY"])
        df = prices["AAA"]
        spy = spy_df["Close"].reindex(df.index).ffill()
        ratio = df["Close"] / spy
        assert snap.loc["AAA", "rs_3m"] == pytest.approx(ratio.iloc[-1] / ratio.iloc[-1 - P.rs_lookback] - 1)

    def test_short_history_excluded(self, trend_bars, short_bars, spy_df):
        prices = {"AAA": trend_bars, "SHORT": short_bars, "SPY": spy_df}
        snap = build_snapshot(prices, P, spy=prices["SPY"])
        assert "SHORT" not in snap.index and "AAA" in snap.index

    def test_rs_rank(self, trend_bars, spy_df):
        from tests.conftest import make_bars
        prices = {"AAA": trend_bars, "BBB": make_bars(np.arange(100.0, 400.0)), "SPY": spy_df}
        snap = build_snapshot(prices, P, spy=prices["SPY"])
        assert snap["rs_rank"].max() == pytest.approx(1.0)
        assert snap["rs_rank"].min() > 0.0  # pct rank of the lowest of 3 (ties may lift it)
