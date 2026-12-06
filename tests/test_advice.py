"""ADV-xx: screener/advice.py — buy/sell signals, mutual exclusion, decision priority matrix,
stop-loss references, advise_all alignment, market notes."""
import pandas as pd
import pytest

from screener.advice import AdviceParams, STOP_METHODS, advise, advise_all, buy_signals, sell_signals, stop_reference
from screener.market import MarketView
from screener.screen import CONDITIONS, DEFAULT_WEIGHTS, HARD, SCORE, Thresholds, run_screen
from tests.conftest import GOOD_ROW, make_snapshot

T = Thresholds()
AP = AdviceParams()


def row(**overrides):
    return pd.Series({**GOOD_ROW, **overrides})


def all_modes(mode):
    return {c.key: mode for c in CONDITIONS}


class TestBuySignals:
    def test_good_row_has_signals(self):
        buys = buy_signals(row(), T, AP)
        text = " ".join(buys)
        assert "價格帶量站上 VWMA" in text          # vol_ratio 1.5 > 1.2
        assert "RSI 在 50 到 70 之間" in text
        assert "Aroon-Up > 70" in text
        assert "EMA 多頭排列" in text
        assert "週線 MACD" in text

    def test_without_heavy_volume(self):
        buys = buy_signals(row(vol_ratio=1.0), T, AP)
        text = " ".join(buys)
        assert "價格站上 VWMA" in text and "帶量" not in text

    def test_no_signals_when_bearish(self):
        buys = buy_signals(row(dif=-1.0, dea=-0.5, close=90.0, vwma=100.0, sma=101.0, rsi=40.0,
                               mfi=40.0, aroon_up=10.0, aroon_down=80.0, ao=-1.0, ao_rising=False,
                               coppock=-1.0, ema_align=False, wk_macd_above0=False), T, AP)
        assert buys == []


class TestSellSignals:
    @pytest.mark.parametrize("overrides,expected_fragment", [
        ({"macd_death_5d": True}, "死叉"),
        ({"dif": -1.0, "dea": -0.5}, "0 軸之下"),
        ({"close": 85.0}, "跌破籌碼峰支撐"),                       # close < vp_val(90)
        ({"close": 95.0, "vwma": 100.0, "sma": 105.0}, "量價背離"),     # close<vwma & vwma<sma
        ({"close": 95.0, "vwma": 100.0, "sma": 99.0, "vol_ratio": 1.5}, "帶量跌破 VWMA"),  # close<vwma, vwma>=sma, heavy
        ({"rsi": 45.0}, "RSI 跌破 50"),
        ({"mfi": 45.0}, "MFI 跌破 50"),
        ({"aroon_down": 80.0, "aroon_up": 20.0}, "強勁下跌"),
        ({"close": 90.0, "ema_mid_val": 95.0}, "跌破 EMA60"),
    ])
    def test_each_sell_signal(self, overrides, expected_fragment):
        sells = sell_signals(row(**overrides), T, AP)
        assert any(expected_fragment in s for s in sells), sells

    def test_volume_break_and_divergence_are_mutually_exclusive(self):
        """ADV: close < VWMA with VWMA < SMA reports 量價背離 only, not 带量跌破."""
        sells = sell_signals(row(close=95.0, vwma=100.0, sma=105.0, vol_ratio=2.0), T, AP)
        text = " ".join(sells)
        assert "量價背離" in text and "帶量跌破" not in text

    def test_support_uses_val_by_default(self):
        r = row(close=92.0, vp_val=90.0, vp_poc=105.0)  # above VAL, below POC
        assert not any("籌碼峰" in s for s in sell_signals(r, T, AP))
        assert any("跌破籌碼峰支撐（POC" in s for s in sell_signals(r, Thresholds(support="POC"), AP))


class TestDecisionPriority:
    """ADV-18: sells>=2 beats everything; then unmet_hard; then overbought; then score; else buy."""

    def advise(self, r, score=80.0, unmet=None):
        unmet = unmet or []
        return advise(r, unmet, score, T, AP, None)

    def test_two_sells_forces_sell_even_with_unmet_hard(self):
        r = row(macd_death_5d=True, rsi=45.0)
        from screener.screen import CONDITION_BY_KEY
        a = self.advise(r, unmet=[CONDITION_BY_KEY["aroon_up"]])
        assert a["action"] == "賣出／減碼" and a["level"] == "強"

    def test_unmet_hard_watch(self):
        from screener.screen import CONDITION_BY_KEY
        a = self.advise(row(), unmet=[CONDITION_BY_KEY["rsi_lt70"]])
        assert a["action"] == "觀望" and "必要條件" in a["headline"]

    def test_overbought_watch(self):
        assert self.advise(row(rsi=75.0))["action"] == "觀望"
        assert self.advise(row(mfi=85.0))["action"] == "觀望"  # MFI > 80

    def test_low_score_watch(self):
        a = self.advise(row(), score=60.0)
        assert a["action"] == "觀望" and "低於買進門檻" in a["headline"]

    def test_buy_levels(self):
        assert self.advise(row(), score=80.0)["action"] == "買進"
        assert self.advise(row(), score=80.0)["level"] == "一般"
        assert self.advise(row(), score=90.0)["level"] == "積極"  # >= buy_score + 15

    def test_single_sell_goes_to_notes_not_action(self):
        a = self.advise(row(rsi=45.0))
        assert a["action"] == "買進" and any("1 個轉弱訊號" in n for n in a["notes"])


class TestStopReference:
    def test_three_methods(self):
        r = row()
        assert stop_reference(r, T, AdviceParams(stop_method=STOP_METHODS[0])) == pytest.approx(90.0)   # VAL
        assert stop_reference(r, T, AdviceParams(stop_method=STOP_METHODS[1])) == pytest.approx(95.0)   # EMA60
        assert stop_reference(r, T, AdviceParams(stop_method=STOP_METHODS[2])) == pytest.approx(110.0 - 2 * 2.0)  # close - 2*ATR

    def test_stop_pct(self):
        a = advise(row(), [], 80.0, T, AP, None)
        assert a["stop_pct"] == pytest.approx((90.0 / 110.0 - 1) * 100)


class TestAdviseAll:
    def test_alignment_with_run_screen(self, good_snapshot=None):
        snap = make_snapshot({"AAA": {}, "BBB": {"rsi": 75.0}, "CCC": {"mfi": 40.0, "rsi": 45.0}})
        modes = all_modes(SCORE) | {c.key: HARD for c in CONDITIONS if c.default == HARD}
        out = run_screen(snap, modes, dict(DEFAULT_WEIGHTS), T, top_n=15)
        adv = advise_all(out["all"], out, T, AP, None)
        assert list(adv.index) == list(out["all"].index)
        assert set(adv.columns) == {"advice", "advice_level", "advice_headline", "buy_signals", "sell_signals",
                                    "advice_notes", "stop_ref", "stop_pct", "unmet_hard"}
        assert adv.loc["BBB", "advice"] == "觀望"   # RSI 75 -> 超買
        assert adv.loc["CCC", "advice"] == "賣出／減碼"  # MFI 跌破 50 + ... (>=2 sell signals)


class TestMarketNotes:
    def market(self, verdict):
        return MarketView(stage="復甦", growth_up=True, inflation_up=False, verdict=verdict)

    @pytest.mark.parametrize("verdict,low,high,fragment", [
        ("順風", 0.8, 1.0, "順風"), ("中性", 0.5, 0.7, "中性"), ("逆風", 0.2, 0.4, "逆風"),
    ])
    def test_position_note(self, verdict, low, high, fragment):
        a = advise(row(), [], 80.0, T, AP, self.market(verdict))
        assert any(fragment in n and f"{low:.0%}–{high:.0%}" in n for n in a["notes"])

    def test_sector_favor_note(self):
        mv = MarketView(stage="復甦", growth_up=True, inflation_up=False, verdict="中性")
        a = advise(row(sector_favor=0.0), [], 80.0, T, AP, mv)
        assert any("逆風產業" in n for n in a["notes"])
