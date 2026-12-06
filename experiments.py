"""Stage 3 experiments: one-factor-at-a-time comparisons, a factorial grid for PBO, the three
statistical tests (Diebold-Mariano on excess return, Deflated Sharpe Ratio, PBO via CSCV) and
walk-forward validation. Everything runs on a precomputed point-in-time snapshot panel.

Usage:
    python experiments.py                 # full experiment set (writes backtest/output/experiments/)
    python experiments.py --quick         # one-factor set only, no factorial grid
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

from backtest import (OUT_DIR, REBALANCE_FREQS, default_modes, load_or_build_panel, make_regime_fn,
                      make_snapshot_fn, run_backtest, wrap_regime)
from screener.advice import STOP_METHODS
from screener.backtest_data import fetch_sp500_history, load_backtest_prices
from screener.indicators import IndicatorParams
from screener.market import load_macro
from backtest import load_vix_history
from screener.screen import CONDITIONS, DEFAULT_WEIGHTS, HARD, OFF, SCORE, Thresholds

EXP_DIR = OUT_DIR / "experiments"
HARD_KEYS = [c.key for c in CONDITIONS if c.default == HARD]
MIN_PICKS = 5          # walk-forward rule: a candidate must average at least this many picks per rebalance
ROUND_TRIP_COST = 0.0015  # stage-0 cost criterion: 0.15% per round trip (0.075% per side, no slippage term)
FOLDS = [  # (in-sample start, in-sample end, out-of-sample end)
    ("2021-01-01", "2022-12-31", "2023-12-31"),
    ("2021-01-01", "2023-12-31", "2024-12-31"),
    ("2021-01-01", "2024-12-31", "2025-12-31"),
    ("2021-01-01", "2025-12-31", "2026-12-31"),
]


@dataclass(frozen=True)
class Config:
    name: str = "baseline"
    top_n: int = 15
    rebalance: str = "weekly"
    stop: str = STOP_METHODS[0]
    support: str = "VAL"
    use_stop: bool = True
    fee: float = 0.001
    slippage: float = 0.0005
    regime: str = "none"          # none / exposure / sector / both
    hard_off: tuple = ()          # hard conditions switched off
    hard_to_score: tuple = ()     # hard conditions demoted to scoring
    all_score: bool = False       # every hard condition demoted to scoring
    no_score: bool = False        # scoring conditions off (hard filter only, ranked by rs_3m)

    def modes(self) -> dict:
        m = default_modes()
        for k in self.hard_off:
            m[k] = OFF
        for k in self.hard_to_score:
            m[k] = SCORE
        if self.all_score:
            for k in HARD_KEYS:
                m[k] = SCORE
        if self.no_score:
            for k, v in m.items():
                if v == SCORE:
                    m[k] = OFF
        return m


def one_factor_configs() -> list[Config]:
    cfgs = [Config()]
    for k in HARD_KEYS:
        cfgs += [replace(Config(), name=f"ablate_off_{k}", hard_off=(k,)),
                 replace(Config(), name=f"ablate_score_{k}", hard_to_score=(k,))]
    cfgs += [replace(Config(), name="all_hard_to_score", all_score=True),
             replace(Config(), name="hard_only", no_score=True)]
    cfgs += [replace(Config(), name=f"top{n}", top_n=n) for n in (5, 10, 20, 30)]
    cfgs += [replace(Config(), name=f"rebal_{r}", rebalance=r) for r in REBALANCE_FREQS if r != "weekly"]
    cfgs += [replace(Config(), name="stop_POC", support="POC"),
             replace(Config(), name="stop_EMA60", stop=STOP_METHODS[1]),
             replace(Config(), name="stop_2ATR", stop=STOP_METHODS[2]),
             replace(Config(), name="stop_none", use_stop=False)]
    cfgs += [replace(Config(), name=f"fee_{f}", fee=f) for f in (0.0, 0.0005, 0.002)]
    cfgs += [replace(Config(), name=f"regime_{r}", regime=r) for r in ("exposure", "sector", "both")]
    return cfgs


def factorial_configs() -> list[Config]:
    cfgs = []
    for n, r, st, hs in itertools.product((5, 15, 30), ("weekly", "monthly"),
                                          ("VAL", "EMA60", "none"), ("default", "off_rsi_lt70", "all_score")):
        c = Config(name=f"fx_n{n}_{r}_{st}_{hs}", top_n=n, rebalance=r)
        if st == "EMA60":
            c = replace(c, stop=STOP_METHODS[1])
        elif st == "none":
            c = replace(c, use_stop=False)
        if hs == "off_rsi_lt70":
            c = replace(c, hard_off=("rsi_lt70",))
        elif hs == "all_score":
            c = replace(c, all_score=True)
        cfgs.append(c)
    return cfgs


def strategy_configs() -> list[Config]:
    """One-factor configs that represent a strategy choice. Cost variants are excluded: fees are
    not something the strategy can choose, so they must not compete in walk-forward selection."""
    return [c for c in one_factor_configs() if not c.name.startswith("fee_")]


class Runner:
    def __init__(self, prices, hist, panel, regime_base, start, end):
        self.prices, self.hist, self.start, self.end = prices, hist, start, end
        self.snapshot_fn = make_snapshot_fn(panel)
        self.regime_base = regime_base
        self.cache: dict[str, dict] = {}

    def run(self, cfg: Config) -> dict:
        key = json.dumps(asdict(cfg), sort_keys=True)
        if key in self.cache:
            return self.cache[key]
        res = run_backtest(self.prices, self.hist, self.start, self.end, top_n=cfg.top_n,
                           th=Thresholds(support=cfg.support),
                           ap=_advice_params(cfg), modes=cfg.modes(), weights=dict(DEFAULT_WEIGHTS),
                           fee=cfg.fee, slippage=cfg.slippage, use_stop=cfg.use_stop,
                           rebalance=cfg.rebalance, snapshot_fn=self.snapshot_fn,
                           regime_fn=wrap_regime(self.regime_base, cfg.regime) if self.regime_base else None)
        res["config"] = cfg
        self.cache[key] = res
        return res


def _advice_params(cfg: Config):
    from screener.advice import AdviceParams
    return AdviceParams(stop_method=cfg.stop)


# --------------------------------------------------------------------------- statistics
def sharpe(r: pd.Series) -> float:
    r = r.dropna()
    return float(r.mean() / r.std() * math.sqrt(252)) if len(r) > 1 and r.std() > 0 else np.nan


def dm_excess_test(rs: pd.Series, rb: pd.Series, n_boot: int = 5000, mean_block: int = 20, seed: int = 0) -> dict:
    """Diebold-Mariano on the loss differential of 'strategy return' vs 'benchmark return':
    d_t = r_strategy - r_benchmark. H0: E[d] <= 0 (no excess return).
    Newey-West HAC t-test + stationary block bootstrap p-value (resampling under the null)."""
    d = (rs - rb).dropna().to_numpy(float)
    T = len(d)
    if T < 20:
        return {"t": np.nan, "p_hac": np.nan, "p_boot": np.nan, "mean_excess_ann": np.nan, "n": T}
    lag = max(1, int(math.floor(4 * (T / 100) ** (2 / 9))))
    d0 = d - d.mean()
    lr = float(d0 @ d0) / T
    for k in range(1, lag + 1):
        lr += 2 * (1 - k / (lag + 1)) * float(d0[:-k] @ d0[k:]) / T
    se = math.sqrt(max(lr, 0.0) / T)
    t = d.mean() / se if se > 0 else np.nan
    p_hac = 1 - NormalDist().cdf(t) if not math.isnan(t) else np.nan

    rng = np.random.default_rng(seed)
    null, obs, p = d0, d.mean(), 1.0 / mean_block
    ar = np.arange(T)
    hits = 0
    for _ in range(n_boot):
        jump = rng.random(T) < p
        jump[0] = True
        first = np.where(jump)[0]
        gid = np.cumsum(jump) - 1
        base = rng.integers(0, T, size=len(first))[gid]
        sample = null[(base + (ar - first[gid])) % T]
        hits += sample.mean() >= obs
    return {"t": t, "p_hac": float(p_hac), "p_boot": (hits + 1) / (n_boot + 1),
            "mean_excess_ann": float(d.mean() * 252), "n": T, "hac_lag": lag}


def deflated_sharpe(sr: float, trial_srs, T: int, skew: float, kurt: float) -> dict:
    """Bailey & Lopez de Prado (2014). sr / trial_srs are per-period (daily) Sharpe ratios;
    kurt is the non-excess kurtosis of the returns."""
    s = np.asarray([x for x in trial_srs if x is not None and not math.isnan(x)], float)
    N = len(s)
    if N < 2 or not math.isfinite(sr) or T < 5:
        return {"dsr": np.nan, "sr0": np.nan, "n_trials": N}
    v = float(np.var(s, ddof=1))
    emc = 0.5772156649
    nd = NormalDist()
    sr0 = math.sqrt(v) * ((1 - emc) * nd.inv_cdf(1 - 1.0 / N) + emc * nd.inv_cdf(1 - 1.0 / (N * math.e)))
    denom = math.sqrt(max(1e-12, 1 - skew * sr + (kurt - 1) / 4 * sr ** 2))
    return {"dsr": nd.cdf((sr - sr0) * math.sqrt(T - 1) / denom), "sr0": sr0, "n_trials": N}


def pbo_cscv(R: pd.DataFrame, S: int = 12) -> dict:
    """Probability of backtest overfitting (Bailey et al. 2014), combinatorially symmetric
    cross-validation on a T x N matrix of daily returns (rows = days, columns = trials)."""
    A = R.to_numpy(float)
    T, N = A.shape
    blocks = np.array_split(np.arange(T), S)
    lam = []
    for is_b in itertools.combinations(range(S), S // 2):
        is_idx = np.concatenate([blocks[b] for b in is_b])
        oos_idx = np.concatenate([blocks[b] for b in range(S) if b not in is_b])
        with np.errstate(divide="ignore", invalid="ignore"):
            sr_is = np.nan_to_num(A[is_idx].mean(0) / A[is_idx].std(0), nan=-np.inf)
            sr_oos = A[oos_idx].mean(0) / A[oos_idx].std(0)
        best = int(np.argmax(sr_is))
        rank = 1 + int(np.nansum(sr_oos > sr_oos[best]))   # 1 = best out of sample
        omega = (N + 1 - rank) / (N + 1)                  # rank 1 -> omega = N/(N+1); bottom half -> omega < 0.5
        lam.append(math.log(omega / (1 - omega)))
    lam = np.array(lam)
    return {"pbo": float((lam <= 0).mean()), "median_lambda": float(np.median(lam)), "n_splits": len(lam),
            "n_trials": N, "n_days": T}


def _moments(r: pd.Series) -> tuple[float, float]:
    x = r.dropna().to_numpy(float)
    m, s = x.mean(), x.std()
    if len(x) < 4 or s == 0:
        return 0.0, 3.0
    z = (x - m) / s
    return float((z ** 3).mean()), float((z ** 4).mean())


# --------------------------------------------------------------------------- walk-forward
def window_sharpe(res: dict, a, b) -> float:
    return sharpe(res["equity"].pct_change().loc[a:b])


def window_picks(res: dict, a, b) -> float:
    rb = res["rebalances"]
    rb = rb[(rb["date"] >= pd.Timestamp(a)) & (rb["date"] <= pd.Timestamp(b))]
    return float(rb["n_picks"].mean()) if len(rb) else 0.0


def walk_forward(runner: Runner, candidates: list[Config], cost_cfg: dict | None = None) -> dict:
    """For each fold pick the candidate with the highest in-sample Sharpe among those averaging
    >= MIN_PICKS picks per rebalance (rule fixed in advance), then take its out-of-sample returns.
    The out-of-sample segments are stitched into one equity curve."""
    rows, oos_parts, picks_log = [], [], []
    for is_start, is_end, oos_end in FOLDS:
        scored = []
        for cfg in candidates:
            res = runner.run(cfg)
            scored.append((cfg, window_sharpe(res, is_start, is_end), window_picks(res, is_start, is_end)))
        eligible = [x for x in scored if x[2] >= MIN_PICKS] or scored
        best = max(eligible, key=lambda x: ( -np.inf if math.isnan(x[1]) else x[1]))
        res = runner.run(best[0])
        r_is = res["equity"].pct_change().loc[is_start:is_end].dropna()
        sk, ku = _moments(r_is)
        dsr = deflated_sharpe(best[1] / math.sqrt(252), [x[1] / math.sqrt(252) for x in scored], len(r_is), sk, ku)
        oos = res["equity"].pct_change().loc[pd.Timestamp(is_end) + pd.Timedelta(days=1):oos_end].dropna()
        oos_parts.append(oos)
        rows.append({"fold": len(rows) + 1, "is_start": is_start, "is_end": is_end, "oos_end": oos_end,
                     "selected": best[0].name, "is_sharpe": best[1], "is_avg_picks": best[2],
                     "oos_sharpe": sharpe(oos), "oos_return": float((1 + oos).prod() - 1),
                     "dsr": dsr["dsr"], "dsr_sr0": dsr["sr0"], "n_candidates": len(scored)})
        picks_log.append({"fold": len(rows), "eligible": len(eligible)})
    stitched = pd.concat(oos_parts)
    return {"folds": pd.DataFrame(rows), "stitched": stitched, "picks_log": picks_log}


def evaluate_oos(stitched: pd.Series, spy: pd.Series, label: str) -> dict:
    """Stage-0 acceptance criteria on an out-of-sample daily return series."""
    spy = spy.reindex(stitched.index).fillna(0.0)
    eq, sp = (1 + stitched).cumprod(), (1 + spy).cumprod()

    def dd(s):
        return float((s / s.cummax() - 1).min())

    dm = dm_excess_test(stitched, spy)
    return {"label": label, "days": len(stitched), "total_return": float(eq.iloc[-1] - 1),
            "spy_total_return": float(sp.iloc[-1] - 1),
            "cagr": float(eq.iloc[-1] ** (252 / len(eq)) - 1), "spy_cagr": float(sp.iloc[-1] ** (252 / len(sp)) - 1),
            "sharpe": sharpe(stitched), "spy_sharpe": sharpe(spy),
            "max_drawdown": dd(eq), "spy_max_drawdown": dd(sp), **dm}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="one-factor set only (no factorial grid)")
    ap.add_argument("--start", default="2021-01-01")
    ap.add_argument("--end", default=str(pd.Timestamp.today().date()))
    ap.add_argument("--rebuild-panel", action="store_true")
    args = ap.parse_args()

    EXP_DIR.mkdir(parents=True, exist_ok=True)
    hist = fetch_sp500_history()
    tickers = sorted(set(hist["ticker"]))
    print(f"[exp] loading prices for {len(tickers)} historical members…", flush=True)
    prices = load_backtest_prices(tickers, period="max")
    missing = sorted(set(tickers) - set(prices))
    print(f"[exp] {len(prices)} tickers with prices; {len(missing)} without (mostly delisted/acquired)", flush=True)
    panel = load_or_build_panel(prices, hist, IndicatorParams(), pd.Timestamp(args.start) - pd.Timedelta(days=10),
                                rebuild=args.rebuild_panel)
    print(f"[exp] panel: {len(panel)} rows, {panel.index.get_level_values(0).nunique()} days", flush=True)
    regime_base = make_regime_fn(prices, load_macro(), load_vix_history())
    runner = Runner(prices, hist, panel, regime_base, args.start, args.end)

    configs = one_factor_configs() + ([] if args.quick else factorial_configs())
    names = [c.name for c in configs]
    assert len(set(names)) == len(names), "duplicate config names"
    rows, returns = [], {}
    t0 = time.time()
    for i, cfg in enumerate(configs):
        res = runner.run(cfg)
        m = res["metrics"]
        flat = {"name": cfg.name, "group": "one_factor" if cfg in one_factor_configs() else "factorial", **asdict(cfg)}
        for section in ("strategy", "spy_buy_hold", "spy_exposure_matched"):
            flat.update({f"{section}_{k}": v for k, v in m[section].items()})
        flat.update({k: v for k, v in m.items() if not isinstance(v, dict)})
        rows.append(flat)
        returns[cfg.name] = res["equity"].pct_change()
        if (i + 1) % 10 == 0 or i == len(configs) - 1:
            print(f"[exp] {i + 1}/{len(configs)} runs, {time.time() - t0:.0f}s", flush=True)
    results = pd.DataFrame(rows)
    results.to_csv(EXP_DIR / "results.csv", index=False)
    R = pd.DataFrame(returns)
    R.to_csv(EXP_DIR / "daily_returns.csv")

    # ---- walk-forward on the strategy candidates (rule fixed in advance)
    candidates = strategy_configs()
    wf = walk_forward(runner, candidates)
    folds = wf["folds"]
    base = runner.run(Config())
    spy_full = base["spy"].pct_change()
    oos = evaluate_oos(wf["stitched"], spy_full, "walk_forward")
    default_oos = evaluate_oos(base["equity"].pct_change().loc["2023-01-01":], spy_full.loc["2023-01-01":],
                               "default_config_fixed")

    # ---- stage-0 cost criterion: the selected configs re-run at 0.15% per round trip
    cost_parts = []
    for _, f in folds.iterrows():
        sel = next(c for c in candidates if c.name == f["selected"])
        cfg = replace(sel, fee=ROUND_TRIP_COST / 2, slippage=0.0)
        r = runner.run(cfg)["equity"].pct_change()
        cost_parts.append(r.loc[pd.Timestamp(f["is_end"]) + pd.Timedelta(days=1):f["oos_end"]].dropna())
    cost_oos = evaluate_oos(pd.concat(cost_parts), spy_full, "walk_forward_cost_0.15pct_rt")

    # ---- PBO / DSR on the full trial set
    pbo = pbo_cscv(R) if not args.quick else {"pbo": np.nan}
    full_srs = [sharpe(R[c]) for c in R.columns]
    best_name = R.columns[int(np.nanargmax(full_srs))]
    sk, ku = _moments(R[best_name])
    dsr_full = deflated_sharpe(np.nanmax(full_srs) / math.sqrt(252), [s / math.sqrt(252) for s in full_srs],
                               len(R), sk, ku)

    wf_curve = (1 + wf["stitched"]).cumprod()
    out = pd.DataFrame({"walk_forward": wf_curve,
                        "spy": (1 + spy_full.reindex(wf_curve.index).fillna(0.0)).cumprod(),
                        "default_config": base["equity"].reindex(wf_curve.index)})
    out = out / out.iloc[0]
    out.to_csv(EXP_DIR / "walkforward_equity.csv")
    folds.to_csv(EXP_DIR / "walkforward_folds.csv", index=False)
    summary = {"period": [str(R.index[0].date()), str(R.index[-1].date())], "n_configs": len(configs),
               "n_tickers_with_prices": len(prices), "n_tickers_without_prices": len(missing),
               "tickers_without_prices_sample": missing[:15], "pbo": pbo, "dsr_full_period": dsr_full,
               "best_full_period_config": best_name, "oos": [oos, default_oos, cost_oos],
               "folds": folds.to_dict("records")}
    (EXP_DIR / "summary.json").write_text(json.dumps(summary, indent=2, default=float))

    print(f"\n[exp] {len(configs)} configs, {R.index[0].date()} ~ {R.index[-1].date()}, "
          f"{len(prices)}/{len(tickers)} tickers with prices")
    print(f"[exp] best full-period config: {best_name} (Sharpe {np.nanmax(full_srs):.2f}); "
          f"PBO {pbo['pbo']:.0%}, DSR {dsr_full['dsr']:.2f} (N={len(configs)})")
    print(folds[["fold", "is_end", "oos_end", "selected", "is_sharpe", "oos_sharpe", "oos_return", "dsr"]]
          .round(3).to_string(index=False))
    for e in (oos, default_oos, cost_oos):
        print(f"[oos] {e['label']:28s} CAGR {e['cagr']:+.1%} vs SPY {e['spy_cagr']:+.1%} | Sharpe {e['sharpe']:.2f} vs "
              f"{e['spy_sharpe']:.2f} | maxDD {e['max_drawdown']:.1%} vs {e['spy_max_drawdown']:.1%} | "
              f"DM p(HAC) {e['p_hac']:.3f}, p(boot) {e['p_boot']:.3f}")


if __name__ == "__main__":
    main()
