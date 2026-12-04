"""Transport hyperparameters for the one-predictor segment model (no leakage).

Model for an outcome in a target country t, transferred from a source s, with
one binary predictor (environmental worry above versus at or below midpoint):

    p_low  = Phi(c + delta)
    p_high = Phi(c + delta + a * beta_s)

beta_s is the source's marginal probit contrast,
    beta = Phi^-1(p_high) - Phi^-1(p_low),
and c is calibrated (delta = 0) so that the target's composition w_t (share of
high-worry people, from weights) reproduces the source's national level p_s:

    (1 - w_t) Phi(c) + w_t Phi(c + a beta_s) = p_s

The paper's hyperparameters come from probits adjusted for five predictors and
do not apply to this raw two-segment contrast, so they are re-estimated here:

    a      for every ordered pair of countries (s, t), the slope through the
           origin of the targets' contrasts on the sources' contrasts over the
           outcomes; a_mean and a_sd over pairs
    delta  for every pair and outcome, the shift that maps the calibrated
           prediction onto the target's national level (at a = a_mean);
           delta_mean and delta_rms over pairs and outcomes

Leakage control: the target country's whole region and the projected outcome
are left out (leave-region-and-outcome-out), as in backtest_update.py.

Usage
-----
    python segment_transport.py --shares transport_output/issp_segment_shares.csv \
        --target ES --outcome pay_higher_prices --out transport_output

Output: segment_transport_<target>_<outcome>.json
"""

from __future__ import annotations

import argparse
import json
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

from backtest_stress import REGION

PREDICTOR = "env_worry"
CLIP = (0.005, 0.995)


def segment_summary(shares: pd.DataFrame, predictor: str = PREDICTOR) -> pd.DataFrame:
    """One row per country and outcome: p_low, p_high, w (high share), level, beta."""
    sub = shares[shares.predictor == predictor]
    wide = sub.pivot_table(index=["country", "outcome"], columns="segment",
                           values=["weighted_share", "weight_sum", "n", "n_yes"])
    out = pd.DataFrame({
        "p_low": wide[("weighted_share", 0)],
        "p_high": wide[("weighted_share", 1)],
        "n_low": wide[("n", 0)], "n_high": wide[("n", 1)],
        "w": wide[("weight_sum", 1)] / (wide[("weight_sum", 0)] + wide[("weight_sum", 1)]),
    }).dropna()
    out["level"] = (1 - out.w) * out.p_low + out.w * out.p_high
    lo, hi = (norm.ppf(np.clip(out[c], *CLIP)) for c in ("p_low", "p_high"))
    out["beta"] = hi - lo
    return out.reset_index()


def calibrate_c(level: float, w: float, a: float, beta: float) -> float:
    """Intercept c with (1 - w) Phi(c) + w Phi(c + a beta) = level."""
    f = lambda c: (1 - w) * norm.cdf(c) + w * norm.cdf(c + a * beta) - level
    return brentq(f, -10, 10)


def shift_to_level(level_t: float, w: float, c: float, a: float, beta: float) -> float:
    """delta that moves the calibrated prediction onto the target's level."""
    f = lambda d: (1 - w) * norm.cdf(c + d) + w * norm.cdf(c + d + a * beta) - level_t
    return brentq(f, -10, 10)


def transport_hyperparameters(summary: pd.DataFrame, target: str, outcome: str) -> dict:
    region = REGION.get(target)
    pool = sorted(c for c in summary.country.unique()
                  if c in REGION and REGION[c] != region)
    outs = sorted(o for o in summary.outcome.unique() if o != outcome)
    tab = summary.set_index(["country", "outcome"])

    slopes = []
    for s, t in permutations(pool, 2):
        bs = np.array([tab.loc[(s, o), "beta"] for o in outs if (s, o) in tab.index and (t, o) in tab.index])
        bt = np.array([tab.loc[(t, o), "beta"] for o in outs if (s, o) in tab.index and (t, o) in tab.index])
        if len(bs) >= 3:
            slopes.append(float(bt @ bs / (bs @ bs)))
    a_mean, a_sd = float(np.mean(slopes)), float(np.std(slopes, ddof=1))

    deltas = []
    for s, t in permutations(pool, 2):
        for o in outs:
            if (s, o) not in tab.index or (t, o) not in tab.index:
                continue
            src, tgt = tab.loc[(s, o)], tab.loc[(t, o)]
            c = calibrate_c(src.level, tgt.w, a_mean, src.beta)
            deltas.append(shift_to_level(tgt.level, tgt.w, c, a_mean, src.beta))
    deltas = np.array(deltas)

    return {
        "target": target, "outcome": outcome, "predictor": PREDICTOR,
        "left_out_region": region, "pool": pool, "outcomes_used": outs,
        "n_pairs": len(slopes), "n_delta": int(len(deltas)),
        "a_mean": a_mean, "a_sd": a_sd,
        "delta_mean": float(deltas.mean()), "delta_sd": float(deltas.std(ddof=1)),
        "delta_rms": float(np.sqrt(np.mean(deltas**2))),
        "note": "a_sd and delta spread include sampling noise of the segment shares.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--shares", type=Path, default=Path("transport_output/issp_segment_shares.csv"))
    parser.add_argument("--target", default="ES")
    parser.add_argument("--outcome", default="pay_higher_prices")
    parser.add_argument("--out", type=Path, default=Path("transport_output"))
    args = parser.parse_args()

    summary = segment_summary(pd.read_csv(args.shares))
    result = transport_hyperparameters(summary, args.target, args.outcome)
    path = args.out / f"segment_transport_{args.target}_{args.outcome}.json"
    path.write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k not in ("pool", "outcomes_used")}, indent=2))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
