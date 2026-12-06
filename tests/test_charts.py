"""CRT-xx: screener/charts.py — resample logic and chart construction smoke tests (no pixel checks)."""
import pandas as pd
import plotly.graph_objects as go
import pytest

from screener.charts import MIN_INDICATOR_BARS, TIMEFRAMES, resample_bars, stock_chart
from screener.indicators import IndicatorParams

P = IndicatorParams()


class TestResample:
    def test_daily_passthrough(self, trend_bars):
        out = resample_bars(trend_bars, "日線")
        assert out is trend_bars or out.equals(trend_bars)

    def test_weekly_aggregation(self):
        # 10 business days = 2 weeks
        from tests.conftest import make_bars
        import numpy as np
        close = np.arange(10.0)
        df = make_bars(close, start="2026-01-05")  # Monday
        wk = resample_bars(df, "週線")
        assert len(wk) == 2
        assert wk["Open"].iloc[0] == df["Open"].iloc[0]
        assert wk["High"].iloc[0] == df["High"].iloc[:5].max()
        assert wk["Close"].iloc[0] == df["Close"].iloc[4]
        assert wk["Volume"].iloc[0] == df["Volume"].iloc[:5].sum()
        # the still-running last week is dated by the latest trading day
        assert wk.index[-1] == df.index[-1]

    @pytest.mark.parametrize("tf", ["月線", "季線", "年線"])
    def test_longer_timeframes(self, trend_bars, tf):
        out = resample_bars(trend_bars, tf)
        assert len(out) < len(trend_bars)
        assert out.index[-1] == trend_bars.index[-1]
        assert out["High"].max() == trend_bars["High"].max()

    def test_empty(self):
        df = pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"], index=pd.DatetimeIndex([]))
        assert resample_bars(df, "週線").empty


class TestStockChart:
    def test_full_chart_with_extras(self, trend_bars):
        fig = stock_chart(trend_bars, "AAA", P, ["RSI", "AO"], timeframe="日線")
        assert isinstance(fig, go.Figure)
        assert len(fig.data) >= 5  # candles + VPVR + 3 EMAs/VWMA + volume + MACD parts + extras

    def test_short_history_no_indicators(self, short_bars):
        assert len(short_bars) < MIN_INDICATOR_BARS
        fig = stock_chart(short_bars, "AAA", P, ["RSI"], timeframe="日線")  # extra ignored
        assert isinstance(fig, go.Figure) and len(fig.data) == 3  # candles + VPVR + volume only

    def test_weekly_timeframe(self, trend_bars):
        wk = resample_bars(trend_bars, "週線")
        fig = stock_chart(wk, "AAA", P, [], timeframe="週線")
        assert isinstance(fig, go.Figure)
