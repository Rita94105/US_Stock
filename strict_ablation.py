"""Attribution for the document-faithful ("strict") rules: WHY they trail SPY (diagnostics only).

strict_backtest.py reports the eight pre-specified strict variants. This script takes apart the
four technical-only ones (the four that add the financial thresholds hold only 0.5%-4% of the
equity, so they are mostly cash by construction):

  1. gap decomposition   SPY -> SPY at the average invested fraction -> SPY at the actual daily
                         fraction -> gross strategy -> net; annualised log growth, exactly additive
  2. benchmarks          cap-weighted SPY vs an equal-weight index of the point-in-time universe
  3. entry ablation      drop each of the six entry conditions one at a time; no entry condition
  4. exits               which sell events fired, the P&L and holding period of the exits they
                         caused alone, and what the sold stock did after the sale
  5. signal power        among the stocks passing the other five entry conditions, do those passing
                         condition k earn more over the next 5 / 10 / 21 days?
  6. yearly table

These are diagnostics on data that has already been seen. They are not rule variants to adopt:
picking one of them would add to the trial count in VALIDATION_PLAN.md.

Usage:
    python strict_ablation.py            # 36 backtests, a few minutes; writes backtest/output/strict_ablation/
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

from ablation import (FWD_HORIZONS, _frac, _num, _pct, _table, bucket_table, condition_power,
                      equal_weight_index, exit_stats, exposure_before, forward_excess, loss_decomposition,
                      post_exit_returns, yearly)
from backtest import OUT_DIR, load_or_build_panel, make_snapshot_fn, panel_fingerprint, run_backtest
from experiments import dm_excess_test
from screener.backtest_data import BENCHMARK, fetch_sp500_history, load_backtest_prices
from screener.indicators import IndicatorParams
from screener.screen import DEFAULT_WEIGHTS, Thresholds
from screener.strict_rules import SELL_LABELS, STRICT_LABELS, strict_conditions, strict_passed_except
from strict_backtest import build_events

OUT = OUT_DIR / "strict_ablation"
P = IndicatorParams()
TH = Thresholds()
VARIANTS = [("event_any", "weekly"), ("event_two", "weekly"), ("event_any", "monthly"), ("event_two", "monthly")]
VARIANT_LABELS = {v: f"{'任一訊號' if v[0] == 'event_any' else '兩個訊號'}／{'每週' if v[1] == 'weekly' else '每月'}"
                  for v in VARIANTS}
ENTRY_KEYS = list(STRICT_LABELS)
ENTRY_SHORT = {
    "macd_above_zero_golden": "MACD 水上金叉",
    "price_above_vwma_vwma_above_sma": "價格高於 VWMA，且 VWMA 高於 SMA",
    "aroon_up_gt70_down_lt30": "Aroon-Up > 70 且 Aroon-Down < 30",
    "ao_positive_rising": "AO 大於 0 且持續放大",
    "rsi_mfi_between_50_70": "RSI 與 MFI 都介於 50 到 70",
    "above_ema20_60_and_support": "價格站上 EMA20／EMA60，且未跌破籌碼峰支撐",
}
MULTI = "兩個以上的賣出訊號同時出現"
RSI_BINS = [-np.inf, 50, 60, 70, 80, np.inf]


# --------------------------------------------------------------------------- runs
def run_strict(prices, snapshot_fn, events, start, end, sell_rule, rebalance, pass_fn=None,
               fee=0.001, slippage=0.0005, top_n=15) -> dict:
    return run_backtest(prices, None, start, end, top_n=top_n, th=TH, weights=dict(DEFAULT_WEIGHTS),
                        snapshot_fn=snapshot_fn, strict=True, sell_rule=sell_rule, events=events,
                        rebalance=rebalance, strict_pass_fn=pass_fn, fee=fee, slippage=slippage)


def entry_variants() -> list[tuple[str, object]]:
    """(label, strict_pass_fn or None): each drops ONE entry condition; the last drops all."""
    out = [("原本的 6 個進場條件", None)]
    out += [(f"拿掉「{ENTRY_SHORT[k]}」", strict_passed_except((k,))) for k in ENTRY_KEYS]
    out.append(("不使用進場條件（所有股票都列入，依計分排序）", lambda snap, t: pd.Series(True, index=snap.index)))
    return out


def result_row(res: dict) -> dict:
    m, rb = res["metrics"], res["rebalances"]
    return {"cagr": m["strategy"]["cagr"], "sharpe": m["strategy"]["sharpe"],
            "max_drawdown": m["strategy"]["max_drawdown"], "avg_exposure": m["avg_exposure"],
            "turnover_per_year": m["turnover_per_year"], "win_rate": m["win_rate"],
            "profit_factor": m["profit_factor"], "spy_at_exposure_cagr": m["spy_exposure_matched"]["cagr"],
            "avg_passing": float(rb["n_picks"].mean()) if len(rb) else np.nan,
            "zero_pick_rate": float((rb["n_picks"] == 0).mean()) if len(rb) else np.nan,
            "sells_per_year": m["n_sells"] / (len(res["equity"]) / 252)}


def exit_group(reason: str) -> str:
    keys = reason.split(" + ")
    return SELL_LABELS[keys[0]] if len(keys) == 1 else MULTI


def exit_events(trades: pd.DataFrame, cal: pd.DatetimeIndex) -> pd.DataFrame:
    """Per sell event: how often it took part in an exit, and the P&L / holding period of the
    exits it caused on its own (exits with several events at once are one separate row)."""
    table, overall = exit_stats(trades, cal)
    if not len(table):
        return pd.DataFrame()
    rows = []
    for k, label in SELL_LABELS.items():
        part = [r for r in table.index if k in r.split(" + ")]
        if not part:
            continue
        alone = table.loc[k] if k in table.index else None
        rows.append({"event": label, "fires": int(sum(table.loc[r, "n_sells"] for r in part)),
                     "n_alone": int(alone["n_sells"]) if alone is not None else 0,
                     "pnl_pct_alone": float(alone["pnl"] / alone["value"]) if alone is not None else np.nan,
                     "hold_days_alone": float(alone["hold_days_mean"]) if alone is not None else np.nan})
    multi = [r for r in table.index if " + " in r]
    if multi:
        n, v, p = (float(table.loc[multi, c].sum()) for c in ("n_sells", "value", "pnl"))
        rows.append({"event": MULTI, "fires": int(n), "n_alone": int(n), "pnl_pct_alone": p / v,
                     "hold_days_alone": float(np.average(table.loc[multi, "hold_days_mean"],
                                                         weights=table.loc[multi, "n_sells"]))})
    out = pd.DataFrame(rows).sort_values("fires", ascending=False).reset_index(drop=True)
    out["share_of_exits"] = out["fires"] / int(table["n_sells"].sum())
    out.attrs["overall"] = overall
    return out


# --------------------------------------------------------------------------- report
def build_report(ctx: dict) -> str:
    L = [f"# 文件嚴格版歸因分析：為什麼輸給 SPY", "",
         f"- 期間：{ctx['start']} ~ {ctx['end']}；股票池：S&P 500 歷史成分股（{ctx['n_tickers']} 檔有價格）。",
         "- 分析對象是 8 個事先指定版本中「只用技術面條件」的 4 個。另外 4 個加上財務門檻的版本平均只有 0.5% 到 4% 的資金投入股市，"
         "結果幾乎等於持有現金，沒有拆解的意義。",
         "- 文件嚴格版的規則：6 個進場條件全部符合才買進；每檔投入總資金的 1/15，選不到就留現金；持股只因賣出訊號出場；不使用停損。",
         "- 本文件只做診斷，沒有挑選任何新的設定。", "",
         "## 1. 總落差拆解", "",
         "以年化對數報酬計算，各段落差可以精確相加。每一欄是一個版本。", ""]
    dec, labels = ctx["decomposition"], [VARIANT_LABELS[v] for v in VARIANTS]
    c = {v: dec[v]["cagr"] for v in VARIANTS}
    g = {v: dec[v]["gap_log"] for v in VARIANTS}
    steps = [("買入持有 SPY", lambda v: c[v]["spy"]),
             ("SPY，固定只持有策略的平均投入比例", lambda v: c[v]["spy_at_average_exposure"]),
             ("SPY，按策略每天的實際投入比例", lambda v: c[v]["spy_at_exposure"]),
             ("策略，不計手續費與滑價", lambda v: c[v]["strategy_gross"]),
             ("策略，計入手續費與滑價", lambda v: c[v]["strategy_net"])]
    fmt = {VARIANT_LABELS[v]: _pct for v in VARIANTS}
    L += [_table(pd.DataFrame([{"步驟": s, **{VARIANT_LABELS[v]: f(v) for v in VARIANTS}} for s, f in steps]),
                 {"步驟": str, **fmt}), "",
          "每一步相對上一步的落差（年化對數報酬 ×100，負數代表落後）：", ""]
    gaps = [("現金比例：平均只投入一部分資金", "cash_level"),
            ("持有現金的時機：投入比例低於平均的日子，SPY 的報酬平均較高", "cash_timing"),
            ("選股：投入的資金選到的股票", "stock_selection"), ("交易成本", "trading_cost")]
    L += [_table(pd.DataFrame([{"落差來源": name, **{VARIANT_LABELS[v]: g[v][key] * 100 for v in VARIANTS}}
                               for name, key in gaps] + [{"落差來源": "合計", **{VARIANT_LABELS[v]: dec[v]["total"] * 100 for v in VARIANTS}}]),
                 {"落差來源": str, **{k: (lambda x: f"{x:+.1f}") for k in fmt}}), "",
          "各段落差的佔比（正數代表該段落造成落後，負數代表該段落反而有幫助，合計為 100%）：", "",
          _table(pd.DataFrame([{"落差來源": name, **{VARIANT_LABELS[v]: dec[v]["share_of_gap"][key] for v in VARIANTS}}
                               for name, key in gaps]), {"落差來源": str, **{k: _frac for k in fmt}}), "",
          "「現金比例」是平均投入比例本身造成的落後。「持有現金的時機」是實際落後多出來的部分。直接量測的結果：", ""]
    for v in VARIANTS:
        L.append(f"- {VARIANT_LABELS[v]}：SPY 上漲的日子，前一天收盤的平均投入比例是 {ctx['expo_before'][v][0]:.1%}；"
                 f"SPY 下跌的日子是 {ctx['expo_before'][v][1]:.1%}。")
    L += ["", "## 2. 基準：市值加權（SPY）與等權重", "",
          "成分股等權重指數（每日再平衡、不計成本）用來區分「選股不好」與「大型股表現特別好」。", ""]
    b = ctx["bench"]
    L += [_table(b, {"name": str, "cagr": _pct, "sharpe": lambda x: _num(x), "max_drawdown": _pct,
                     "dm_p_vs_strategy": lambda x: _num(x, 3)}), "",
          "## 3. 進場條件消融", "",
          "每一列只拿掉一個進場條件，其餘規則不變。最後一列是對照組：不使用任何進場條件。"
          "「投入資金的報酬差」是策略年化報酬減去「SPY 按同樣投入比例」的年化報酬，用來區分選股好壞與資金閒置。", ""]
    a = ctx["ablation"]
    for col in ("cagr", "d_cagr", "avg_exposure", "selection_gap"):
        t = a.pivot(index="label", columns="variant", values=col).reindex(columns=labels).reset_index()
        if col == "cagr":
            L += ["年化報酬：", "", _table(t, {"label": str, **fmt}), ""]
        elif col == "d_cagr":
            L += ["相對原本 6 個條件的差異（百分點）：", "",
                  _table(t, {"label": str, **{k: (lambda x: f"{x * 100:+.1f}") for k in fmt}}), ""]
        elif col == "avg_exposure":
            L += ["平均投入股市的資金比例：", "", _table(t, {"label": str, **{k: _frac for k in fmt}}), ""]
        else:
            L += ["投入資金的報酬差（策略年化報酬減去 SPY 按同樣投入比例的年化報酬，百分點）：", "",
                  _table(t, {"label": str, **{k: (lambda x: f"{x * 100:+.1f}") for k in fmt}}), ""]
    L += ["## 4. 出場：哪個賣出訊號造成虧損", ""]
    for v in VARIANTS:
        lab = VARIANT_LABELS[v]
        e, ov = ctx["exit_events"][v], ctx["exit_overall"][v]
        pe = ctx["post_exit"][v]
        L += [f"### {lab}", "",
              f"- 每年賣出約 {ov['sells_per_year']:.0f} 次；平均持有 {ov['hold_days_mean']:.1f} 個交易日"
              f"（中位數 {ov['hold_days_median']:.0f} 天）；每次賣出的交易成本約 {ov['cost_per_sell_pct']:.2%}。",
              f"- {ov['share_sold_within_5d']:.0%} 的賣出發生在建立部位後 5 個交易日內，"
              f"{ov['share_sold_within_21d']:.0%} 在 21 個交易日內。", "",
              _table(e, {"event": str, "fires": str, "share_of_exits": _frac, "n_alone": str,
                         "pnl_pct_alone": lambda x: _pct(x, 2), "hold_days_alone": lambda x: _num(x, 1)}), "",
              "「參與次數」：該訊號參與的賣出次數（與其他訊號同時出現也計入）。「單獨觸發」的各欄只計該訊號單獨造成賣出的情況。"
              "「損益率」已扣除交易成本。", "",
              "被賣掉的股票在賣出之後的表現（從賣出當天的開盤價算到 h 個交易日後的收盤價，扣除同期間 SPY 的報酬）：", "",
              _table(pe, {"reason": str, "n_sells": str, **{c: (lambda x: _pct(x, 2)) for c in pe.columns if c.endswith(" 日")}}), "",
              "正數代表被賣掉的股票之後漲得比 SPY 多，也就是賣出反而少賺；負數代表賣出是對的。", ""]
    L += ["## 5. 進場條件本身有沒有鑑別力", "",
          "在每個篩選日，只看「通過其他五個進場條件」的股票，比較通過與未通過某一條件的股票，之後 5 / 10 / 21 個交易日的報酬"
          "（扣除同期間 SPY 的報酬）。每個篩選日等權重。沒有股票可以比較時（例如從來沒有股票未通過該條件）就不列出。", ""]
    p = ctx["power"]
    p = p[p["n_dates"] > 0]
    L += [_table(p, {"condition": lambda k: ENTRY_SHORT.get(k, k), "horizon": lambda x: f"{x} 日",
                     "pass_rate_within_others": _frac, "avg_pass": lambda x: _num(x, 1), "avg_fail": lambda x: _num(x, 1),
                     "excess_pass": _pct, "excess_fail": _pct, "spread": lambda x: _pct(x, 2),
                     "t_stat": lambda x: _num(x, 2), "n_dates": str}), "",
          "各進場條件在每週五全部成分股中的通過比例：", "",
          _table(ctx["funnel"], {"condition": lambda k: "六個條件全部通過" if k == "all_hard" else ENTRY_SHORT.get(k, k),
                                  "pass_rate": _frac, "avg_passing": lambda x: _num(x, 1)}), "",
          "RSI 分組（只看通過其他五個進場條件的股票；之後 21 個交易日的超額報酬）：", "",
          _table(ctx["rsi_buckets"], {"bucket": str, "share": _frac, "excess": _pct}), "",
          "## 6. 每年度報酬", ""]
    y = ctx["yearly"]
    L += [_table(y.reset_index().rename(columns={"index": "year"}).assign(year=lambda d: d["year"].astype(int)),
                 {"year": str, **{k: _pct for k in y.columns}}), "",
          "## 限制", "",
          "- 81 檔已下市的成分股沒有價格資料，結果仍可能偏樂觀。",
          "- 進場條件消融與對照組是在已經看過的資料上額外跑的版本，只用来了解每個條件的作用，不可以從中挑一個來採用；"
          "若要採用，需用新資料驗證。",
          "- 「賣出後的表現」假設賣出後就把資金拿去和 SPY 比較，沒有考慮資金會在下一次篩選時再投入。",
          "- 「條件鑑別力」用的是未來報酬，目的是診斷條件有沒有分辨能力，不是進出策略。", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser(description="Attribution of the document-faithful (strict) rules' gap to SPY")
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default=str(pd.Timestamp.today().date()))
    ap.add_argument("--top-n", type=int, default=15)
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    hist = fetch_sp500_history()
    tickers = sorted(set(hist["ticker"]))
    prices = load_backtest_prices(tickers, period="max")
    panel_start = pd.Timestamp(args.start) - pd.Timedelta(days=10)
    panel = load_or_build_panel(prices, hist, P, panel_start, rebuild=args.rebuild)
    snapshot_fn = make_snapshot_fn(panel)
    events = build_events(prices, panel, panel_fingerprint(P, panel_start, prices), rebuild=args.rebuild)
    spy = prices[BENCHMARK]
    cal = spy.index[(spy.index >= pd.Timestamp(args.start)) & (spy.index <= pd.Timestamp(args.end))]
    fridays = cal[cal.dayofweek == 4]
    print(f"[strict_ablation] {len(prices) - 1} tickers with prices, {len(events)} event rows", flush=True)

    ew = equal_weight_index(prices, hist, args.start, args.end)
    ew_r = ew.pct_change()

    def stats(s):
        r = s.pct_change()
        return {"cagr": float(s.iloc[-1] ** (252 / len(s)) - 1), "sharpe": float(r.mean() / r.std() * np.sqrt(252)),
                "max_drawdown": float((s / s.cummax() - 1).min())}

    res, dec, ab_rows, ev, ev_overall, post, strat_r = {}, {}, [], {}, {}, {}, {}
    t0 = time.time()
    for v in VARIANTS:
        sell_rule, rebalance = v
        base = run_strict(prices, snapshot_fn, events, args.start, args.end, sell_rule, rebalance, top_n=args.top_n)
        gross = run_strict(prices, snapshot_fn, events, args.start, args.end, sell_rule, rebalance,
                           fee=0.0, slippage=0.0, top_n=args.top_n)
        res[v], strat_r[v] = base, base["equity"].pct_change()
        dec[v] = loss_decomposition(base, gross)
        for label, fn in entry_variants():
            r = base if fn is None else run_strict(prices, snapshot_fn, events, args.start, args.end, sell_rule,
                                                  rebalance, pass_fn=fn, top_n=args.top_n)
            ab_rows.append({"variant": VARIANT_LABELS[v], "label": label, **result_row(r)})
            print(f"[strict_ablation] {VARIANT_LABELS[v]:12s} {label[:22]:24s} CAGR {r['metrics']['strategy']['cagr']:+.1%}  "
                  f"exposure {r['metrics']['avg_exposure']:.0%}  [{time.time() - t0:.0f}s]", flush=True)
        tr = base["trades"]
        e = exit_events(tr, cal)
        ev[v] = e
        ov = dict(e.attrs["overall"])
        tb, _ = exit_stats(gross["trades"], cal)     # same exits without fees / slippage
        net_pnl_pct = float(tr.loc[tr["side"] == "SELL", "pnl"].sum() / tr.loc[tr["side"] == "SELL", "value"].sum())
        ov["cost_per_sell_pct"] = float(tb["pnl"].sum() / tb["value"].sum()) - net_pnl_pct
        ev_overall[v] = ov
        post[v] = post_exit_returns(tr, prices, cal, group=exit_group)
        post[v].to_csv(OUT / f"post_exit_{sell_rule}_{rebalance}.csv", index=False)
        e.to_csv(OUT / f"exit_events_{sell_rule}_{rebalance}.csv", index=False)
    abl = pd.DataFrame(ab_rows)
    base_cagr = abl[abl["label"] == "原本的 6 個進場條件"].set_index("variant")["cagr"]
    abl["d_cagr"] = abl["cagr"] - abl["variant"].map(base_cagr)
    abl["selection_gap"] = abl["cagr"] - abl["spy_at_exposure_cagr"]
    abl.to_csv(OUT / "entry_ablation.csv", index=False)

    bench = pd.DataFrame([{"name": "SPY（市值加權，買入持有）", **stats(res[VARIANTS[0]]["spy"])},
                          {"name": "成分股等權重指數", **stats(ew)}]
                         + [{"name": f"{VARIANT_LABELS[v]}（計成本）", **stats(res[v]["equity"]),
                             "dm_p_vs_strategy": dm_excess_test(strat_r[v], res[v]["spy"].pct_change())["p_hac"]}
                            for v in VARIANTS])
    bench["dm_p_vs_strategy"] = bench["dm_p_vs_strategy"].fillna(np.nan)
    bench.to_csv(OUT / "benchmarks.csv", index=False)

    close = panel["close"].unstack().reindex(cal).ffill()
    tickers = list(close.columns)
    # the entry conditions are evaluated with the production function, one screening day at a
    # time (it expects a single date's snapshot), then stacked into wide (date x ticker) frames
    parts = {k: [] for k in ENTRY_KEYS}
    for d in fridays:
        met_d = strict_conditions(panel.xs(d), TH).reindex(tickers)
        for k in ENTRY_KEYS:
            parts[k].append(met_d[k].fillna(False).to_numpy(bool))
    met_f = {k: pd.DataFrame(np.vstack(parts[k]), index=fridays, columns=tickers) for k in ENTRY_KEYS}
    rsi_f = panel["rsi"].unstack().reindex(cal).ffill().loc[fridays]
    ex_f = {h: x.loc[fridays] for h, x in forward_excess(close, spy["Close"]).items()}
    power, funnel = condition_power(met_f, ex_f)
    power.to_csv(OUT / "condition_power.csv", index=False)
    funnel.to_csv(OUT / "funnel.csv", index=False)
    others = np.logical_and.reduce([v.to_numpy(bool) for k, v in met_f.items() if k != "rsi_mfi_between_50_70"])
    rsi_buckets = bucket_table(others, rsi_f.to_numpy(float), ex_f[21].to_numpy(float), RSI_BINS)
    rsi_buckets.to_csv(OUT / "rsi_buckets.csv", index=False)

    y = {"SPY": res[VARIANTS[0]]["spy"].pct_change(), "成分股等權重": ew_r}
    y.update({VARIANT_LABELS[v]: strat_r[v] for v in VARIANTS})
    yr = yearly(y)
    yr.to_csv(OUT / "yearly.csv")

    summary = {"period": [str(cal[0].date()), str(cal[-1].date())], "n_tickers_with_prices": len(prices) - 1,
               "decomposition": {VARIANT_LABELS[v]: dec[v] for v in VARIANTS},
               "benchmarks": bench.to_dict("records"), "entry_ablation": abl.to_dict("records")}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=float))
    ctx = {"start": str(cal[0].date()), "end": str(cal[-1].date()), "n_tickers": len(prices) - 1,
           "decomposition": dec, "bench": bench, "ablation": abl, "exit_events": ev, "exit_overall": ev_overall,
           "post_exit": post, "power": power, "funnel": funnel, "rsi_buckets": rsi_buckets, "yearly": yr,
           "expo_before": {v: exposure_before(res[v], spy) for v in VARIANTS}}
    (OUT / "report.md").write_text(build_report(ctx))

    print(f"\n[strict_ablation] results -> {OUT}")
    for v in VARIANTS:
        g = dec[v]["gap_log"]
        print(f"  {VARIANT_LABELS[v]:12s} CAGR {dec[v]['cagr']['strategy_net']:+.1%}  total gap {dec[v]['total'] * 100:+.1f}  "
              f"cash(level) {g['cash_level'] * 100:+.1f}  cash(timing) {g['cash_timing'] * 100:+.1f}  "
              f"selection {g['stock_selection'] * 100:+.1f}  cost {g['trading_cost'] * 100:+.1f}")


if __name__ == "__main__":
    main()
