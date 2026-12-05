"""Plotly charts for the stock detail view."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .indicators import IndicatorParams, compute_indicators, volume_profile

UP, DOWN = "#26a69a", "#ef5350"
EXTRA_INDICATORS = ["RSI", "MFI", "KDJ", "AO", "Aroon", "Coppock"]
LIGHT = {"bg": "#ffffff", "text": "#31333f", "grid": "#e3e3e8", "ref": "#6f7076"}

# K 線週期：每一根 K 棒代表的時間、預設顯示的根數、日線轉換的方式
TIMEFRAMES = {
    "日線": {"rule": None, "bars": 250, "unit": "一個交易日"},
    "週線": {"rule": "W-FRI", "bars": 250, "unit": "一週"},
    "月線": {"rule": "ME", "bars": 120, "unit": "一個月"},
    "季線": {"rule": "QE", "bars": 80, "unit": "一季"},
    "年線": {"rule": "YE", "bars": 40, "unit": "一年"},
}
MIN_INDICATOR_BARS = 40  # fewer bars than this: candles and volume only


def resample_bars(df: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Daily bars -> weekly / monthly / quarterly / yearly bars."""
    rule = TIMEFRAMES[timeframe]["rule"]
    if rule is None:
        return df
    out = df.resample(rule).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"})
    out = out.dropna(subset=["Close"])
    if len(out):
        # bars are dated by the end of their period; the last (still running) period is dated by the latest trading day
        out.index = pd.DatetimeIndex(list(out.index[:-1]) + [df.index[-1]])
    return out


def chart_palette(theme: dict | None) -> dict:
    """Colors matching the active Streamlit theme, so labels stay readable on the chart background."""
    if theme and theme.get("type") == "dark":
        return {
            "bg": theme.get("backgroundColor") or "#0e1117",
            "text": theme.get("textColor") or "#fafafa",
            "grid": theme.get("secondaryBackgroundColor") or "#262730",
            "ref": theme.get("textColor") or "#b9bbbf",
        }
    return LIGHT


def _hline(fig, y, text, row, color):
    fig.add_hline(y=y, line_dash="dot", line_color=color, line_width=1,
                  annotation_text=text, annotation_font_color=color, annotation_font_size=10,
                  row=row, col=1)


def stock_chart(df: pd.DataFrame, ticker: str, p: IndicatorParams, extra: list[str], bars: int | None = None,
                theme: dict | None = None, timeframe: str = "日線") -> go.Figure:
    pal = chart_palette(theme)
    spec = TIMEFRAMES[timeframe]
    bars = spec["bars"] if bars is None else bars
    full = len(df) >= MIN_INDICATOR_BARS  # indicators need enough history
    extra = [e for e in extra if e in EXTRA_INDICATORS] if full else []
    ind = compute_indicators(df, p) if full else None
    lookback = min(bars, len(df))
    vp = volume_profile(df, lookback, p.vp_bins)
    unit = {"日線": "日", "週線": "週", "月線": "月", "季線": "季", "年線": "年"}[timeframe]
    rows = 2 + (1 if full else 0) + len(extra)
    fig = make_subplots(
        rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.03,
        row_heights=([0.45, 0.12, 0.18] if full else [0.7, 0.3]) + [0.18] * len(extra),
        specs=[[{"secondary_y": True}]] + [[{}]] * (rows - 1),
    )

    # row 1: candles, EMA system, VWMA, volume profile (VPVR)
    fig.add_trace(go.Candlestick(x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
                                 name="K 線", increasing_line_color=UP, decreasing_line_color=DOWN), row=1, col=1)
    fig.add_trace(go.Bar(x=vp["volume"], y=vp["price"], orientation="h", name=f"VPVR（近 {lookback} {unit}）",
                         marker_color="rgba(120,140,170,0.55)", hoverinfo="skip"), row=1, col=1, secondary_y=True)
    if full:
        for col, label, color in (("ema_short", f"EMA{p.ema_short}", "#f5a623"),
                                  ("ema_mid", f"EMA{p.ema_mid}", "#2962ff"),
                                  ("ema_long", f"EMA{p.ema_long}", "#9c27b0"),
                                  ("vwma", f"VWMA{p.vwma_period}", "#00897b")):
            fig.add_trace(go.Scatter(x=ind.index, y=ind[col], mode="lines", name=label, line=dict(width=1.3, color=color)),
                          row=1, col=1)
    for key, label in (("vah", "VAH"), ("poc", "POC"), ("val", "VAL")):
        _hline(fig, vp[key], f"{label} {vp[key]:.2f}", 1, pal["ref"])

    # row 2: volume
    up_day = df["Close"] >= df["Open"]
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="成交量", showlegend=False,
                         marker_color=[UP if u else DOWN for u in up_day]), row=2, col=1)

    # row 3: MACD (only with enough history)
    row = 3
    if full:
        hist = ind["dif"] - ind["dea"]
        fig.add_trace(go.Bar(x=ind.index, y=hist, name="DIF − DEA", showlegend=False,
                             marker_color=[UP if v >= 0 else DOWN for v in hist]), row=3, col=1)
        fig.add_trace(go.Scatter(x=ind.index, y=ind["dif"], name="DIF", line=dict(width=1.2, color="#2962ff")), row=3, col=1)
        fig.add_trace(go.Scatter(x=ind.index, y=ind["dea"], name="DEA", line=dict(width=1.2, color="#f5a623")), row=3, col=1)
        _hline(fig, 0, "0", 3, pal["ref"])
        row = 4

    # optional indicator rows
    for name in extra:
        if name == "RSI":
            fig.add_trace(go.Scatter(x=ind.index, y=ind["rsi"], name="RSI", line=dict(width=1.4)), row=row, col=1)
            for y in (50, 70, 30):
                _hline(fig, y, str(y), row, pal["ref"])
        elif name == "MFI":
            fig.add_trace(go.Scatter(x=ind.index, y=ind["mfi"], name="MFI", line=dict(width=1.4, color="#00897b")), row=row, col=1)
            for y in (50, 80, 20):
                _hline(fig, y, str(y), row, pal["ref"])
        elif name == "KDJ":
            fig.add_trace(go.Scatter(x=ind.index, y=ind["kdj_k"], name="K", line=dict(width=1.2)), row=row, col=1)
            fig.add_trace(go.Scatter(x=ind.index, y=ind["kdj_d"], name="D", line=dict(width=1.2, color="#f5a623")), row=row, col=1)
            for y in (50, 80, 20):
                _hline(fig, y, str(y), row, pal["ref"])
        elif name == "AO":
            rising = ind["ao"] > ind["ao"].shift(1)
            fig.add_trace(go.Bar(x=ind.index, y=ind["ao"], name="AO", showlegend=False,
                                 marker_color=[UP if r else DOWN for r in rising]), row=row, col=1)
            _hline(fig, 0, "0", row, pal["ref"])
        elif name == "Aroon":
            fig.add_trace(go.Scatter(x=ind.index, y=ind["aroon_up"], name="Aroon-Up", line=dict(width=1.3)), row=row, col=1)
            fig.add_trace(go.Scatter(x=ind.index, y=ind["aroon_down"], name="Aroon-Down", line=dict(width=1.3, color=DOWN)), row=row, col=1)
            for y in (70, 50, 30):
                _hline(fig, y, str(y), row, pal["ref"])
        elif name == "Coppock":
            fig.add_trace(go.Scatter(x=ind.index, y=ind["coppock"], name="Coppock", line=dict(width=1.4, color="#9c27b0")), row=row, col=1)
            _hline(fig, 0, "0", row, pal["ref"])
        row += 1

    # show the last `bars` sessions on every x axis (axis names: row 1 -> xaxis, then xaxis3, xaxis4, ...)
    start = df.index[-bars] if len(df) > bars else df.index[0]
    fig.layout.xaxis.range = [start, df.index[-1]]
    for r in range(2, rows + 1):
        fig.update_layout({f"xaxis{r + 1}": dict(range=[start, df.index[-1]])})
    # profile bars hang from the right edge on the secondary axis
    vmax = float(vp["volume"].max()) if len(vp["volume"]) else 1.0
    fig.update_layout(xaxis2=dict(overlaying="x", range=[vmax * 0.6, 0], showticklabels=False, showgrid=False))

    fig.update_layout(
        title=f"{ticker} ｜ {timeframe} ｜ 每一根 K 棒代表{spec['unit']}",
        height=260 + 170 * (rows - 1), hovermode="x unified",
        margin=dict(l=40, r=20, t=60, b=30), paper_bgcolor=pal["bg"], plot_bgcolor=pal["bg"],
        font=dict(color=pal["text"], size=12),
        title_font=dict(color=pal["text"], size=15),
        legend=dict(orientation="h", y=1.02, x=0, font=dict(color=pal["text"])),
    )
    fig.update_xaxes(gridcolor=pal["grid"], linecolor=pal["grid"], zerolinecolor=pal["grid"],
                     tickfont=dict(color=pal["text"]))
    fig.update_yaxes(gridcolor=pal["grid"], linecolor=pal["grid"], zerolinecolor=pal["grid"],
                     tickfont=dict(color=pal["text"]))
    fig.update_yaxes(title_text=ticker, row=1, col=1, secondary_y=False)
    fig.update_yaxes(showticklabels=False, row=1, col=1, secondary_y=True)
    fig.update_xaxes(rangeslider_visible=False)
    return fig
