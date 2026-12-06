"""Backtest of the document-faithful ("strict") rules. Pre-specified variants only (no search):
sell rule (any event / two events on the same day) x execution frequency (weekly / monthly)
x point-in-time financial thresholds (off / on). All eight are reported.

Usage:
    python strict_backtest.py            # ~8 runs; writes backtest/output/strict/
"""
from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from backtest import (CACHE_DIR, OUT_DIR, compute_metrics, load_or_build_panel, load_vix_history, make_snapshot_fn,
                      panel_fingerprint, run_backtest)
from experiments import dm_excess_test, deflated_sharpe, pbo_cscv, sharpe, _moments
from screener.backtest_data import fetch_sp500_history, load_backtest_prices, universe_at
from screener.indicators import IndicatorParams, compute_daily_indicators
from screener.screen import DEFAULT_WEIGHTS, Thresholds
from screener.sec_fundamentals import STEPS_FILE, make_fund_pass_fn
from screener.strict_rules import SELL_LABELS, compute_sell_events, support_break_events

EXP_DIR = OUT_DIR / "strict"
P = IndicatorParams()
TH = Thresholds()
VARIANTS = list(itertools.product(("event_any", "event_two"), ("weekly", "monthly"), (False, True)))


def build_events(prices: dict, panel: pd.DataFrame, fingerprint: str, rebuild: bool = False) -> pd.DataFrame:
    f = CACHE_DIR / f"sell_events_{fingerprint}.pkl"
    if f.exists() and not rebuild:
        return pd.read_pickle(f)
    frames = []
    for tk, df in prices.items():
        if tk == "SPY":
            continue
        ev = compute_sell_events(compute_daily_indicators(df, P))
        ev["ticker"] = tk
        frames.append(ev)
    events = pd.concat(frames).set_index("ticker", append=True)
    events.index.names = ["date", "ticker"]
    events = events.sort_index()
    brk = support_break_events(panel, TH)
    brk = brk[brk].rename("support_break")
    events = events.join(brk, how="left")
    events["support_break"] = events["support_break"].fillna(False).astype(bool)
    events.to_pickle(f)
    return events


def name_variant(sell_rule, rebalance, fund):
    return f"strict_{sell_rule}_{rebalance}_{'fund5' if fund else 'tech'}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default=str(pd.Timestamp.today().date()))
    ap.add_argument("--top-n", type=int, default=15)
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    EXP_DIR.mkdir(parents=True, exist_ok=True)

    hist = fetch_sp500_history()
    tickers = sorted(set(hist["ticker"]))
    prices = load_backtest_prices(tickers, period="max")
    print(f"[strict] {len(prices)} tickers with prices", flush=True)
    panel = load_or_build_panel(prices, hist, P, pd.Timestamp(args.start) - pd.Timedelta(days=10))
    snapshot_fn = make_snapshot_fn(panel)
    events = build_events(prices, panel, panel_fingerprint(P, pd.Timestamp(args.start) - pd.Timedelta(days=10), prices),
                          rebuild=args.rebuild)
    print(f"[strict] sell events: {len(events)} rows, {events.shape[1]} signals", flush=True)

    steps = pd.read_parquet(STEPS_FILE)
    fund_pass = make_fund_pass_fn(steps)
    # coverage of the point-in-time financial thresholds
    cov = []
    for d in pd.date_range(args.start, args.end, freq="12MS"):
        members = universe_at(hist, d) & set(prices)
        if members:
            cov.append(len(members & fund_pass(d)) / len(members))
    cov = float(np.mean(cov))

    rows, returns, trades_all, reb_all = [], {}, [], []
    t0 = time.time()
    for sell_rule, rebalance, fund in VARIANTS:
        res = run_backtest(prices, hist, args.start, args.end, top_n=args.top_n, th=TH,
                           weights=dict(DEFAULT_WEIGHTS), snapshot_fn=snapshot_fn, strict=True,
                           sell_rule=sell_rule, events=events, rebalance=rebalance,
                           fund_pass_fn=fund_pass if fund else None)
        name = name_variant(sell_rule, rebalance, fund)
        m = res["metrics"]
        r = res["equity"].pct_change()
        flat = {"name": name, "sell_rule": sell_rule, "rebalance": rebalance, "financial": fund}
        for section in ("strategy", "spy_buy_hold", "spy_exposure_matched"):
            flat.update({f"{section}_{k}": v for k, v in m[section].items()})
        flat.update({k: v for k, v in m.items() if not isinstance(v, dict)})
        dm = dm_excess_test(r, res["spy"].pct_change())
        flat.update({"dm_t": dm["t"], "dm_p_hac": dm["p_hac"], "dm_p_boot": dm["p_boot"]})
        oos = r.loc["2023-01-01":]
        flat.update({"oos_cagr": float((1 + oos).prod() ** (252 / len(oos)) - 1),
                     "oos_sharpe": sharpe(oos), "oos_max_drawdown": float(((1 + oos).cumprod() / (1 + oos).cumprod().cummax() - 1).min())})
        rb = res["rebalances"]
        flat.update({"avg_passing": float(rb["n_picks"].mean()), "zero_pick_rate": float((rb["n_picks"] == 0).mean()),
                     "avg_new_per_rebalance": float(rb["n_new"].mean())})
        rows.append(flat)
        returns[name] = r
        tr = res["trades"].copy()
        tr["variant"] = name
        trades_all.append(tr)
        reb = rb.copy()
        reb["variant"] = name
        reb_all.append(reb)
        print(f"[strict] {name:32s} CAGR {m['strategy']['cagr']:+.1%} (SPY {m['spy_buy_hold']['cagr']:+.1%}, "
              f"SPY@exposure {m['spy_exposure_matched']['cagr']:+.1%}) Sharpe {m['strategy']['sharpe']:.2f} "
              f"maxDD {m['strategy']['max_drawdown']:.1%} exposure {m['avg_exposure']:.0%} "
              f"turnover {m['turnover_per_year']:.0f}x  [{time.time() - t0:.0f}s]", flush=True)

    results = pd.DataFrame(rows)
    results.to_csv(EXP_DIR / "results.csv", index=False)
    R = pd.DataFrame(returns)
    trades = pd.concat(trades_all, ignore_index=True)
    rebalances = pd.concat(reb_all, ignore_index=True)
    trades.to_csv(EXP_DIR / "trades.csv", index=False)
    rebalances.to_csv(EXP_DIR / "rebalances.csv", index=False)

    # which signals actually triggered the exits
    fired = {}
    for variant, g in trades[trades["side"] == "SELL"].groupby("variant"):
        c = {}
        for s in g["reason"]:
            for sig in s.split(" + "):
                c[sig] = c.get(sig, 0) + 1
        fired[variant] = c
    (EXP_DIR / "sell_signal_counts.json").write_text(json.dumps(
        {v: {SELL_LABELS.get(k, k): n for k, n in sorted(c.items(), key=lambda x: -x[1])} for v, c in fired.items()},
        ensure_ascii=False, indent=2))

    # overfitting statistics with the strict variants added to the earlier 83 trials
    earlier = pd.read_csv(OUT_DIR / "experiments" / "daily_returns.csv", index_col=0, parse_dates=True)
    combined = earlier.join(R, how="inner")
    pbo = pbo_cscv(combined)
    srs = [sharpe(combined[c]) for c in combined.columns]
    best = combined.columns[int(np.nanargmax(srs))]
    sk, ku = _moments(combined[best])
    dsr = deflated_sharpe(np.nanmax(srs) / np.sqrt(252), [s / np.sqrt(252) for s in srs], len(combined), sk, ku)
    R.to_csv(EXP_DIR / "daily_returns.csv")

    summary = {"period": [str(R.index[0].date()), str(R.index[-1].date())], "n_variants": len(VARIANTS),
               "n_tickers_with_prices": len(prices), "avg_share_of_members_passing_financials": cov,
               "pbo_with_strict": pbo, "dsr_with_strict": dsr, "best_config_in_combined_set": best}
    (EXP_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    print(f"\n[strict] members passing the 5 financial thresholds (average over time): {cov:.1%}")
    print(f"[strict] PBO incl. strict variants (N={pbo['n_trials']}): {pbo['pbo']:.0%}; "
          f"best config {best} Sharpe {np.nanmax(srs):.2f}, DSR {dsr['dsr']:.2f}")
    cols = ["name", "strategy_cagr", "spy_buy_hold_cagr", "spy_exposure_matched_cagr", "strategy_sharpe", "spy_buy_hold_sharpe",
            "strategy_max_drawdown", "spy_buy_hold_max_drawdown", "avg_exposure", "avg_passing", "zero_pick_rate",
            "turnover_per_year", "n_trades", "win_rate", "profit_factor", "dm_p_hac", "oos_cagr"]
    pd.set_option("display.width", 250)
    print(results[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
