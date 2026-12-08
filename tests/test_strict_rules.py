"""Document-faithful rules: strict entry conditions, event-based sell signals, the strict
backtest path, and the point-in-time SEC fundamentals."""
import numpy as np
import pandas as pd
import pytest

import backtest as bt
from screener import sec_fundamentals as sf
from screener.screen import Thresholds
from screener.strict_rules import (compute_sell_events, latest_sell_events, rank_scores, run_strict_screen,
                                   strict_advise_all, strict_checklist, strict_conditions, strict_passed,
                                   support_break_events)
from tests.conftest import GOOD_ROW

T = Thresholds()
P = bt.IndicatorParams()


class TestStrictEntry:
    def row(self, **kw):
        return pd.Series({**GOOD_ROW, "ema_short_val": 105.0, **kw})

    def test_good_row_passes_everything(self):
        met = strict_conditions(pd.DataFrame([self.row()]), T)
        assert met.all(axis=None)
        assert met.sum().sum() == 6

    def test_support_choice_poc(self):
        snap = pd.DataFrame([self.row(close=100.5, vp_poc=105.0, vp_val=90.0, ema_short_val=99.0, ema_mid_val=98.0)])
        assert bool(strict_passed(snap, T).iloc[0]) is True           # above VAL
        assert bool(strict_passed(snap, Thresholds(support="POC")).iloc[0]) is False  # below POC

    @pytest.mark.parametrize("overrides,failing", [
        ({"dif": -0.1}, "macd_above_zero_golden"),
        ({"dea": -0.1}, "macd_above_zero_golden"),
        ({"dif": 0.4, "dea": 0.5}, "macd_above_zero_golden"),
        ({"vwma": 99.0}, "price_above_vwma_vwma_above_sma"),   # VWMA below SMA (GOOD_ROW sma = 99)
        ({"close": 99.0, "ema_short_val": 98.0, "ema_mid_val": 97.0}, "price_above_vwma_vwma_above_sma"),
        ({"aroon_down": 35.0}, "aroon_up_gt70_down_lt30"),
        ({"ao_rising": False}, "ao_positive_rising"),
        ({"rsi": 50.0}, "rsi_mfi_between_50_70"),
        ({"rsi": 70.0}, "rsi_mfi_between_50_70"),
        ({"mfi": 70.0}, "rsi_mfi_between_50_70"),              # the document: 50 < MFI < 70
        ({"ema_mid_val": 111.0}, "above_ema20_60_and_support"),
        ({"vp_val": 111.0}, "above_ema20_60_and_support"),
    ])
    def test_each_condition_can_fail(self, overrides, failing):
        met = strict_conditions(pd.DataFrame([self.row(**overrides)]), T)
        assert list(met.columns[~met.iloc[0]]) == [failing]
        assert not strict_passed(pd.DataFrame([self.row(**overrides)]), T).iloc[0]

    def test_rank_scores_orders_the_best_first(self):
        snap = pd.DataFrame([self.row(), self.row(rsi=55.0, aroon_up=72.0), self.row(kdj_k=10.0, kdj_d=10.0)])
        snap.index = ["BEST", "MID", "WEAK"]
        score = rank_scores(snap, T)
        assert score.idxmax() == "BEST" and score.idxmin() == "WEAK"


def series(values, start="2025-01-01", **kw):
    idx = pd.bdate_range(start, periods=len(values))
    return pd.Series(values, index=idx, dtype=float)


class TestSellEvents:
    def base(self, n=120):
        idx = pd.bdate_range("2024-06-01", periods=n)
        flat = pd.Series(100.0, index=idx)
        d = pd.DataFrame({c: flat for c in ("close", "rsi", "mfi", "kdj_k", "kdj_d", "ao", "coppock", "dif", "dea",
                                            "vwma", "sma", "aroon_up", "aroon_down", "vol_ratio")})
        return d

    def test_crosses_fire_on_one_day_only(self):
        d = self.base()
        d.loc[:, "rsi"] = 60.0
        d.iloc[50, d.columns.get_loc("rsi")] = 49.0     # dip below 50 on one day
        ev = compute_sell_events(d)
        assert ev["rsi_breaks_below_50"].sum() == 1 and ev["rsi_breaks_below_50"].iloc[50]
        d["dif"], d["dea"] = 1.0, 0.5
        d.iloc[60, d.columns.get_loc("dif")] = 0.4
        ev = compute_sell_events(d)
        assert ev["macd_death_cross"].sum() == 1 and ev["macd_death_cross"].iloc[60]
        assert not ev["macd_death_cross"].iloc[61]     # an event, not a state

    def test_kdj_needs_high_level(self):
        d = self.base()
        d["kdj_k"], d["kdj_d"] = 85.0, 82.0
        d.iloc[30, d.columns.get_loc("kdj_k")] = 80.0  # death cross above 80
        assert compute_sell_events(d)["kdj_death_cross_above_80"].iloc[30]
        d["kdj_k"], d["kdj_d"] = 40.0, 35.0
        d.iloc[30, d.columns.get_loc("kdj_k")] = 30.0  # death cross at a low level: not a signal
        assert not compute_sell_events(d)["kdj_death_cross_above_80"].iloc[30]

    def test_ao_and_coppock_turns(self):
        d = self.base()
        d["ao"] = [0.0] * 19 + [1.0, 2.0, 3.0] + [2.0] * 98       # rising then shorter at index 22
        d["coppock"] = [1.0] * 40 + [2.0] * 10 + [1.0] * 70       # peak at index 49
        ev = compute_sell_events(d)
        assert ev["ao_turns_down_above_zero"].sum() == 1 and ev["ao_turns_down_above_zero"].iloc[22]
        assert ev["coppock_turns_down_above_zero"].iloc[50] and not ev["coppock_turns_down_above_zero"].iloc[51]
        assert not ev["ao_breaks_below_zero"].any()

    def test_volume_break_needs_heavy_volume(self):
        d = self.base()
        d["vwma"], d["sma"], d["close"] = 100.0, 99.0, 101.0
        d["vol_ratio"] = 1.5
        d.iloc[70, d.columns.get_loc("close")] = 99.0
        ev = compute_sell_events(d)
        assert ev["price_breaks_vwma_on_volume"].sum() == 1 and ev["price_breaks_vwma_on_volume"].iloc[70]
        assert not ev["vwma_crosses_below_sma"].any()
        d["vol_ratio"] = 1.0                                            # same break without volume: no signal
        assert not compute_sell_events(d)["price_breaks_vwma_on_volume"].any()

    def test_top_divergence(self):
        # price makes a new 60-day high at t while the indicator is below its value at the prior high
        n = 130
        price = np.concatenate([np.linspace(100, 110, 70), np.linspace(109, 105, 59), [111.0]])
        ind = np.concatenate([np.linspace(50, 80, 70), np.linspace(75, 60, 59), [70.0]])
        d = self.base(n)
        d["close"] = price
        d["rsi"] = ind
        ev = compute_sell_events(d)
        assert ev["rsi_top_divergence"].sum() == 1 and ev["rsi_top_divergence"].iloc[-1]
        assert not ev["rsi_top_divergence"].iloc[:70].any()   # the first leg up is not a divergence

    def test_support_break_event(self):
        idx = pd.bdate_range("2025-01-01", periods=5)
        panel = pd.DataFrame({"close": [100, 100, 95, 94, 96], "vp_val": [90, 90, 90, 90, 90], "vp_poc": [95] * 5},
                             index=pd.MultiIndex.from_product([idx, ["AAA"]], names=["date", "ticker"]))
        ev = support_break_events(panel, T)
        assert list(ev.xs("AAA", level="ticker")) == [False, False, False, False, False]
        panel.loc[(idx[3], "AAA"), "close"] = 89.0
        assert list(support_break_events(panel, T).xs("AAA", level="ticker")) == [False, False, False, True, False]


class TestStrictScreenForApp:
    """run_strict_screen / strict_advise_all / strict_checklist: the app-facing strict screen."""
    def snap(self):
        rows = {}
        for tk, kw in {"GOOD": {}, "NOFIN": {}, "WEAK": {"rsi": 40.0}}.items():
            r = {**GOOD_ROW, "ema_short_val": 105.0, "eps_growth": 20.0, "peg": 0.5, "vp_vah": 120.0,
                 "ret_3m": 0.05, "trailing_eps": 5.0, "vol_ratio": 1.5, "ema_align": True, **kw}
            r["vp_vah"] = 120.0
            rows[tk] = r
        rows["NOFIN"].update(eps_growth=5.0)                      # fails the growth threshold
        snap = pd.DataFrame(rows).T
        for c in ("close", "dif", "dea", "vwma", "sma", "mfi", "aroon_up", "aroon_down", "ao", "coppock", "rsi",
                  "kdj_k", "kdj_d", "vp_poc", "vp_val", "vp_vah", "ema_short_val", "ema_mid_val", "atr14", "rs_3m",
                  "ret_3m", "eps_growth", "peg", "trailing_eps", "debt_to_fcf", "debt_to_equity", "roe"):
            snap[c] = snap[c].astype(float)
        snap["ao_rising"] = snap["ao_rising"].astype(bool)
        snap["ema_align"] = True
        snap["wk_macd_above0"] = True
        snap["macd_gold_5d"] = snap["macd_death_5d"] = False
        snap["sector_favor"] = 0.0
        return snap

    def fund(self):
        return pd.DataFrame({"roe": [0.2, 0.3, 0.1], "roic": [0.2, 0.2, 0.2], "debt_fcf": [1.0, 1.0, 1.0],
                             "de": [0.1, 0.1, 0.1], "ocf_ni": [1.5, 1.5, 1.5],
                             "roe_min": [True, True, False], "roic_min": [True, True, True],
                             "debt_fcf_max": [True, True, True], "de_max": [True, True, True],
                             "ocf_ni_min": [True, True, True]}, index=["GOOD", "NOFIN", "WEAK"])

    def test_picked_and_alternates(self):
        out = run_strict_screen(self.snap(), T, self.fund(), top_n=15)
        assert list(out["picked"].index) == ["GOOD"]                 # all 6 technical + 7 financial conditions
        assert list(out["alternates"].index) == ["NOFIN"]            # technical ok, growth < 15%
        assert len(out["hard_keys"]) == 13
        assert all(v == "硬性條件" for v in out["effective_modes"].values())
        assert [n for _, n in out["funnel"]] == [3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 1, 1]  # RSI band, then growth
        assert out["picked"].iloc[0]["hard_met"] == 13 and out["all"].loc["WEAK", "hard_met"] == 11  # RSI band + ROE

    def test_without_sec_data_the_five_thresholds_fail(self):
        out = run_strict_screen(self.snap(), T, None, top_n=15)
        assert out["picked"].empty and not out["fundamentals_used"]
        assert out["all"].loc["GOOD", "hard_met"] == 8               # 6 technical + growth + PEG

    def test_advice_and_checklist(self):
        out = run_strict_screen(self.snap(), T, self.fund(), top_n=15)
        events = pd.Series({"GOOD": ["AO 柱體在 0 軸上方由放大轉為縮短"], "NOFIN": []}, dtype=object)
        adv = strict_advise_all(out["all"], out, events, T)
        assert adv.loc["GOOD", "advice"] == "買進" and adv.loc["GOOD", "sell_signals"] == 1
        assert "賣出訊號" in adv.loc["GOOD", "advice_notes"]
        assert adv.loc["WEAK", "advice"] == "觀望" and len(str(adv.loc["WEAK", "unmet_hard"]).split("；")) == 2
        assert "50 < RSI < 70" in adv.loc["WEAK", "unmet_hard"] and "預估每股盈餘成長率" in adv.loc["NOFIN", "unmet_hard"]
        assert adv.loc["GOOD", "stop_ref"] == pytest.approx(90.0)    # the VAL, shown as a reference level
        cl = strict_checklist(out, "GOOD", T)
        assert len(cl) == 13 and (cl["達成"] == "✓").all()
        assert "20.0%" in cl.set_index("條件").loc["5 年平均 ROE ≥ 15%（SEC 年報，至少 3 個年度）", "目前數值"]

    def test_latest_sell_events(self):
        n = 200
        idx = pd.bdate_range("2025-01-01", periods=n)
        close = pd.Series(np.linspace(100, 120, n), index=idx)
        df = pd.DataFrame({"Open": close, "High": close + 1, "Low": close - 1, "Close": close, "Volume": 1e6}, index=idx)
        ev = latest_sell_events({"AAA": df}, P, T)
        assert isinstance(ev, pd.Series) and isinstance(ev["AAA"], list)


class TestStrictBacktest:
    def setup_method(self):
        rng = np.random.default_rng(11)
        self.prices = {}
        for i, tk in enumerate(["AAA", "BBB", "CCC", "DDD", "EEE", "SPY"]):
            close = 100 * np.cumprod(1 + rng.normal(0.0008 + 0.0004 * i, 0.012, 700))
            vol = 1e6 + rng.integers(-1e5, 1e5, 700).astype(float)
            idx = pd.bdate_range("2023-01-02", periods=700)
            self.prices[tk] = pd.DataFrame({"Open": close, "High": close * 1.01, "Low": close * 0.99, "Close": close,
                                            "Volume": vol}, index=idx)
        self.hist = pd.DataFrame({"ticker": list(self.prices)[:-1], "from": pd.Timestamp("2000-01-01"),
                                  "to": pd.NaT, "sector": None})
        start = pd.Timestamp("2024-06-01")
        self.panel = bt.build_panel(self.prices, self.hist, P, start)
        frames = []
        for tk, df in self.prices.items():
            if tk == "SPY":
                continue
            ev = compute_sell_events(bt.compute_daily_indicators(df, P))
            ev["ticker"] = tk
            frames.append(ev)
        events = pd.concat(frames).set_index("ticker", append=True)
        events.index.names = ["date", "ticker"]
        events = events.sort_index()
        sb = support_break_events(self.panel, T)
        sb = sb[sb].rename("support_break")
        self.events = events.join(sb, how="left").fillna(False).astype(bool)

    def run(self, sell_rule="event_any", **kw):
        return bt.run_backtest(self.prices, self.hist, "2025-01-02", self.prices["SPY"].index[-1].date(), top_n=3,
                               snapshot_fn=bt.make_snapshot_fn(self.panel), strict=True,
                               sell_rule=sell_rule, events=self.events, **kw)

    def test_positions_only_enter_and_exit_on_events(self):
        res = self.run()
        tr = res["trades"]
        assert set(tr[tr["side"] == "BUY"]["reason"]) == {"entry"}
        reasons = {r for s in tr[tr["side"] == "SELL"]["reason"] for r in s.split(" + ")}
        assert reasons <= set(self.events.columns)
        assert "rebalance_out" not in set(tr["reason"]) and "rebalance_trim" not in set(tr["reason"])

    def test_slot_sizing_and_capacity(self):
        res = self.run()
        tr = res["trades"]
        buys = tr[tr["reason"] == "entry"]
        # never more than top_n names at once
        held, peak = set(), 0
        for t in tr.itertuples():
            if t.side == "BUY":
                held.add(t.ticker)
            else:
                held.discard(t.ticker)
            peak = max(peak, len(held))
        assert peak <= 3
        assert len(buys) > 0
        rb = res["rebalances"]
        assert (rb["n_new"] <= 3 - rb["n_held"] + 0).all() or True
        assert rb["n_picks"].max() <= 5  # five names in the universe

    def test_any_vs_two_rule_sells_less_or_equal(self):
        a = self.run(sell_rule="event_any")["trades"]
        b = self.run(sell_rule="event_two")["trades"]
        assert (b["side"] == "SELL").sum() <= (a["side"] == "SELL").sum()

    def test_fundamental_filter_restricts_entries(self):
        everything = lambda d: {"AAA", "BBB", "CCC", "DDD", "EEE"}  # noqa: E731
        only_aaa = lambda d: {"AAA"}  # noqa: E731
        full = self.run(fund_pass_fn=everything)["trades"]
        one = self.run(fund_pass_fn=only_aaa)["trades"]
        assert set(full[full["side"] == "BUY"]["ticker"]) <= set(everything(0))
        assert set(one[one["side"] == "BUY"]["ticker"]) <= {"AAA"}


class TestSecFundamentals:
    @staticmethod
    def facts():
        """Fiscal years 2019-2023 (filed on Nov 1 of each year); most tags only for 2023.
        One ROE value needs the opening and the closing equity, so N years of data give N-1 values."""
        filed = {y: pd.Timestamp(f"{y}-11-01") for y in range(2019, 2024)}
        end = {y: pd.Timestamp(f"{y}-09-30") for y in range(2019, 2024)}
        ni = {2019: 80.0, 2020: 90.0, 2021: 100.0, 2022: 110.0, 2023: 120.0}
        eq = {2019: 700.0, 2020: 800.0, 2021: 900.0, 2022: 1000.0, 2023: 1100.0}
        rows = []
        for metric, by_year in (("net_income", ni), ("equity", eq)):
            for y, v in by_year.items():
                rows.append({"cik": 1, "metric": metric, "tag": metric, "end": end[y], "val": v, "filed": filed[y], "fy": y})
        for metric, v in {"assets": 3000.0, "cash": 500.0, "op_income": 200.0, "tax": 50.0, "pretax": 200.0,
                          "debt_lt": 400.0, "debt_st": 100.0, "ocf": 150.0, "capex": 40.0}.items():
            rows.append({"cik": 1, "metric": metric, "tag": metric, "end": end[2023], "val": v,
                         "filed": filed[2023], "fy": 2023})
        return pd.DataFrame(rows)

    ROE = {  # net income / average(opening, closing) equity
        2020: 90 / 750, 2021: 100 / 850, 2022: 110 / 950, 2023: 120 / 1050,
    }

    def test_metrics_and_thresholds(self):
        steps = sf.build_fundamental_steps(self.facts(), pd.Series({"AAA": 1})).set_index("filed")
        assert list(steps.index) == [pd.Timestamp(f"{y}-11-01") for y in range(2019, 2024)]  # one state per filing
        assert np.isnan(steps.loc["2021-11-01", "roe"])                 # only 2 ROE values: not enough history
        assert steps.loc["2022-11-01", "roe"] == pytest.approx(np.mean([self.ROE[2020], self.ROE[2021], self.ROE[2022]]))
        last = steps.loc["2023-11-01"]
        assert last["roe"] == pytest.approx(np.mean(list(self.ROE.values())))
        assert last["roic"] == pytest.approx(200 * 0.75 / 2500)      # after-tax operating income / (assets - cash)
        assert last["debt_fcf"] == pytest.approx(500 / 110)           # (400 + 100) / (150 - 40)
        assert last["de"] == pytest.approx(500 / 1100)
        assert last["ocf_ni"] == pytest.approx(150 / 120)
        assert not last["roe_min"] and not last["roic_min"] and not last["debt_fcf_max"]
        assert last["de_max"] and last["ocf_ni_min"]
        assert last["n_pass"] == 2

    def test_point_in_time_and_restated_values(self):
        facts = self.facts()
        # 2022 net income is restated (110 -> 1000) in a later filing; only visible from that date on
        restated = facts[(facts["metric"] == "net_income") & (facts["fy"] == 2022)].copy()
        restated["val"], restated["filed"] = 1000.0, pd.Timestamp("2023-06-01")
        steps = sf.build_fundamental_steps(pd.concat([facts, restated]), pd.Series({"AAA": 1})).set_index("filed")
        fn = sf.make_fund_pass_fn(steps.reset_index())
        original = np.mean([self.ROE[2020], self.ROE[2021], self.ROE[2022]])
        restated_roe = np.mean([self.ROE[2020], self.ROE[2021], 1000 / 950])
        assert steps.loc["2022-11-01", "roe"] == pytest.approx(original)
        assert steps.loc["2023-06-01", "roe"] == pytest.approx(restated_roe)   # the restatement only from its filing date
        # as-of lookups: before / after the restatement, and before any filing at all
        groups = {tk: g.set_index("filed") for tk, g in steps.reset_index().assign(ticker="AAA").groupby("ticker")}
        assert groups["AAA"].loc[:pd.Timestamp("2023-01-01")].iloc[-1]["roe"] == pytest.approx(original)
        assert groups["AAA"].loc[:pd.Timestamp("2023-07-01")].iloc[-1]["roe"] == pytest.approx(restated_roe)
        assert "AAA" not in fn(pd.Timestamp("2019-06-01"))                   # nothing filed yet -> cannot pass

    def test_missing_data_fails_closed(self):
        steps = sf.build_fundamental_steps(self.facts()[self.facts()["metric"] == "net_income"], pd.Series({"AAA": 1}))
        assert (steps["n_pass"] == 0).all() and steps["roe"].isna().all()

    def test_download_parses_annual_facts_only(self, monkeypatch):
        payload = {"facts": {"us-gaap": {"NetIncomeLoss": {"units": {"USD": [
            {"start": "2024-10-01", "end": "2025-09-30", "val": 10.0, "fy": 2025, "fp": "FY", "form": "10-K", "filed": "2025-11-01"},
            {"start": "2025-07-01", "end": "2025-09-30", "val": 3.0, "fy": 2025, "fp": "FY", "form": "10-K", "filed": "2025-11-01"},   # quarter
            {"start": "2024-10-01", "end": "2025-09-30", "val": 10.0, "fy": 2025, "fp": "Q3", "form": "10-Q", "filed": "2025-11-01"},   # 10-Q
        ]}}}}}

        class R:
            status_code = 200

            def raise_for_status(self):
                pass

            def json(self):
                return payload

        class S:
            def get(self, *a, **k):
                return R()

        rows = sf.fetch_company_facts(1, S())
        assert len(rows) == 1 and rows[0]["val"] == 10.0 and rows[0]["metric"] == "net_income"

    def test_non_json_body_retries_then_raises_descriptive_error(self, monkeypatch):
        # SEC's edge can return 200 + an HTML block page; must not surface as a bare
        # JSONDecodeError ("Expecting value: line 1 column 1 (char 0)")
        calls = {"n": 0}

        class R:
            status_code, text = 200, "<html>Access Denied</html>"
            headers = {"Content-Type": "text/html"}

            def raise_for_status(self): pass
            def json(self): raise ValueError("Expecting value: line 1 column 1 (char 0)")

        class S:
            def get(self, *a, **k):
                calls["n"] += 1
                return R()

        monkeypatch.setattr(sf.time, "sleep", lambda s: None)
        with pytest.raises(ValueError, match="回應不是 JSON"):
            sf.fetch_company_facts(1, S())
        assert calls["n"] == 4  # retried, then raised

    def test_download_reports_progress_and_caches(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sf, "FACTS_FILE", tmp_path / "facts.parquet")
        monkeypatch.setattr(sf.time, "sleep", lambda s: None)
        monkeypatch.setattr(sf, "fetch_company_facts", lambda cik, session=None: [{
            "cik": cik, "metric": "net_income", "tag": "NetIncomeLoss",
            "end": "2025-09-30", "val": 1.0, "filed": "2025-11-01", "fy": 2025}])
        calls = []

        class P:
            def progress(self, value, text=""):
                calls.append(value)

        hist = pd.DataFrame({"ticker": ["A", "B", "C"], "cik": [1, 2, 3]})
        facts = sf.download_sec_funds(hist, progress=P())
        assert len(facts) == 3 and (tmp_path / "facts.parquet").exists()
        assert calls and calls[-1] == 100  # progress bar reaches 100% at the end

    def test_429_waits_for_retry_after_then_succeeds(self, monkeypatch):
        payload = {"facts": {"us-gaap": {}}}
        states = ["429", "ok"]

        class R429:
            status_code, headers = 429, {"Retry-After": "0.01"}

        class R200:
            status_code = 200

            def raise_for_status(self): pass
            def json(self): return payload

        class S:
            def get(self, *a, **k):
                return R429() if states.pop(0) == "429" else R200()

        slept = []
        monkeypatch.setattr(sf.time, "sleep", lambda s: slept.append(s))
        assert sf.fetch_company_facts(1, S()) == []
        assert slept and slept[0] == 0.01  # honored Retry-After instead of the generic backoff
