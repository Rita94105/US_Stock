"""Plotly charts for the stock detail view."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .indicators import IndicatorParams, compute_indicators, volume_profile

UP, DOWN = "#26a69a", "#ef5350"
EXTRA_INDICATORS = ["RSI", "MFI", "KDJ", "AO", "Aroon", "Coppock"]
LIGHT = {"bg": "#ffffff", "text": "#31333f", "grid": "#e3e3e8", "ref": "#6f7076"}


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


def stock_chart(df: pd.DataFrame, ticker: str, p: IndicatorParams, extra: list[str], bars: int = 250,
                theme: dict | None = None) -> go.Figure:
    pal = chart_palette(theme)
    ind = compute_indicators(df, p)
    vp = volume_profile(df, p.vp_lookback, p.vp_bins)
    extra = [e for e in extra if e in EXTRA_INDICATORS]
    rows = 3 + len(extra)
    fig = make_subplots(
        rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.03,
        row_heights=[0.45, 0.12] + [0.18] * (rows - 2),
        specs=[[{"secondary_y": True}]] + [[{}]] * (rows - 1),
    )

    # row 1: candles, EMA system, VWMA, volume profile (VPVR)
    fig.add_trace(go.Candlestick(x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
                                 name="K 線", increasing_line_color=UP, decreasing_line_color=DOWN), row=1, col=1)
    fig.add_trace(go.Bar(x=vp["volume"], y=vp["price"], orientation="h", name=f"VPVR（{p.vp_lookback} 日）",
                         marker_color="rgba(120,140,170,0.55)", hoverinfo="skip"), row=1, col=1, secondary_y=True)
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

    # row 3: MACD
    hist = ind["dif"] - ind["dea"]
    fig.add_trace(go.Bar(x=ind.index, y=hist, name="DIF − DEA", showlegend=False,
                         marker_color=[UP if v >= 0 else DOWN for v in hist]), row=3, col=1)
    fig.add_trace(go.Scatter(x=ind.index, y=ind["dif"], name="DIF", line=dict(width=1.2, color="#2962ff")), row=3, col=1)
    fig.add_trace(go.Scatter(x=ind.index, y=ind["dea"], name="DEA", line=dict(width=1.2, color="#f5a623")), row=3, col=1)
    _hline(fig, 0, "0", 3, pal["ref"])

    # optional indicator rows
    row = 4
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
        title=f"{ticker} ｜  EMA {p.ema_short}/{p.ema_mid}/{p.ema_long}、VWMA、VPVR 與技術指標",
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
