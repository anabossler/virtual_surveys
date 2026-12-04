"""Numerically evaluated reference posterior for the one-predictor BVS model.

This is the answer a Dynestyx particle filter must reproduce. Unknowns are the
level shift delta and the attenuation a of the segment model
(segment_transport.py):

    p_low(delta, a)  = Phi(c(a) + delta)
    p_high(delta, a) = Phi(c(a) + delta + a * beta_s)

with c(a) calibrated to the source's national level and the target's
composition w_t. The joint posterior is evaluated on a (delta, a) grid; the
integral over the grid is a numerical approximation.

Phase A (before measurement): prior predictive for the target. It uses the
target's composition w_t but none of its outcome answers, and is compared with
the target's observed (held-out) shares.

Phase B (during measurement): semi-synthetic batches of target respondents.
Each batch draws its segment sizes from w_t and its answers from the target's
observed weighted segment shares, so the generating values (delta*, a*) are
known. This is a recovery check, not an independent empirical validation.
The posterior is updated with each new batch only (no recounting).

Settings fixed in advance: batches +25, +25, +50, +100 (cumulative 25, 50, 100,
200), R = 100 replicates, seed 2026, a 301 x 301 grid spanning +/- 5 prior SD.

Usage
-----
    python bvs_sequential_reference.py --source FI --target ES --outcome pay_higher_prices

Outputs (in --out):
    bvs_reference_<target>_<outcome>.json   phase A and phase B summaries
    bvs_reference_<target>_<outcome>_rep0.npz   grid, posteriors and batch counts
                                            (y_low, m_low, y_high, m_high) of replicate 0
    bvs_reference_<target>_<outcome>.png    joint prior and posteriors, replicate 0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta as beta_dist
from scipy.stats import binom, norm

from segment_transport import CLIP, calibrate_c, segment_summary

INCREMENTS = (25, 25, 50, 100)
REPLICATES = 100
SEED = 2026
GRID = 301
HALF_WIDTH_SD = 5.0
JEFFREYS = 0.5


def weighted_interval(values: np.ndarray, weights: np.ndarray, q=(0.025, 0.975)):
    order = np.argsort(values, axis=None)
    v, w = values.ravel()[order], weights.ravel()[order]
    cdf = np.cumsum(w) / w.sum()
    return [float(np.interp(qi, cdf, v)) for qi in q]


class GridModel:
    def __init__(self, src: pd.Series, tgt: pd.Series, hyper: dict):
        self.beta_s, self.p_s, self.w = float(src.beta), float(src.level), float(tgt.w)
        m_a, s_a = hyper["a_mean"], hyper["a_sd"]
        m_d, s_d = hyper["delta_mean"], hyper["delta_sd"]
        self.a = np.linspace(m_a - HALF_WIDTH_SD * s_a, m_a + HALF_WIDTH_SD * s_a, GRID)
        self.d = np.linspace(m_d - HALF_WIDTH_SD * s_d, m_d + HALF_WIDTH_SD * s_d, GRID)
        self.c = np.array([calibrate_c(self.p_s, self.w, a, self.beta_s) for a in self.a])
        D, A = np.meshgrid(self.d, self.a, indexing="ij")
        C = np.broadcast_to(self.c[None, :], D.shape)
        self.D, self.A = D, A
        self.p_low = np.clip(norm.cdf(C + D), 1e-12, 1 - 1e-12)
        self.p_high = np.clip(norm.cdf(C + D + A * self.beta_s), 1e-12, 1 - 1e-12)
        self.level = (1 - self.w) * self.p_low + self.w * self.p_high
        self.log_prior = norm.logpdf(D, m_d, s_d) + norm.logpdf(A, m_a, s_a)

    def truth(self, tgt: pd.Series) -> dict:
        """Generating values: a* from the contrasts, delta* from the low segment."""
        lo, hi = (norm.ppf(np.clip(tgt[k], *CLIP)) for k in ("p_low", "p_high"))
        a_star = float((hi - lo) / self.beta_s)
        c_star = calibrate_c(self.p_s, self.w, a_star, self.beta_s)
        return {"a": a_star, "delta": float(lo - c_star), "level": float(tgt.level),
                "p_low": float(tgt.p_low), "p_high": float(tgt.p_high)}

    def log_lik(self, y_low, m_low, y_high, m_high):
        return binom.logpmf(y_low, m_low, self.p_low) + binom.logpmf(y_high, m_high, self.p_high)

    def summarise(self, log_post: np.ndarray, truth: dict) -> dict:
        w = np.exp(log_post - log_post.max())
        w /= w.sum()
        out = {}
        for name, grid in (("delta", self.D), ("a", self.A), ("level", self.level),
                           ("p_low", self.p_low), ("p_high", self.p_high)):
            mean = float((w * grid).sum())
            sd = float(np.sqrt((w * (grid - mean) ** 2).sum()))
            lo, hi = weighted_interval(grid, w)
            out[name] = {"mean": mean, "sd": sd, "lo": lo, "hi": hi,
                         "covered": bool(lo <= truth[name] <= hi)}
        cov = (w * (self.D - out["delta"]["mean"]) * (self.A - out["a"]["mean"])).sum()
        out["corr_delta_a"] = float(cov / (out["delta"]["sd"] * out["a"]["sd"]))
        mass_edge = w[[0, -1], :].sum() + w[:, [0, -1]].sum()
        out["mass_on_grid_edge"] = float(mass_edge)
        return out


def local_only(y: int, m: int, truth_level: float) -> dict:
    """Jeffreys Beta posterior for the national share from the local sample alone."""
    lo, hi = beta_dist.ppf([0.025, 0.975], y + JEFFREYS, m - y + JEFFREYS)
    mean = (y + JEFFREYS) / (m + 2 * JEFFREYS)
    return {"mean": float(mean), "lo": float(lo), "hi": float(hi),
            "covered": bool(lo <= truth_level <= hi)}


def run(model: GridModel, truth: dict, rng: np.random.Generator, keep: bool = False):
    log_post = model.log_prior.copy()
    rows, kept = [], [log_post.copy()] if keep else None
    counts = []
    m_cum = y_cum = 0
    for inc in INCREMENTS:
        m_high = rng.binomial(inc, model.w)
        m_low = inc - m_high
        y_low = rng.binomial(m_low, truth["p_low"])
        y_high = rng.binomial(m_high, truth["p_high"])
        counts.append((y_low, m_low, y_high, m_high))
        log_post += model.log_lik(y_low, m_low, y_high, m_high)  # new batch only
        m_cum, y_cum = m_cum + inc, y_cum + y_low + y_high
        rows.append({"n": m_cum, "combined": model.summarise(log_post, truth),
                     "local": local_only(y_cum, m_cum, truth["level"])})
        if keep:
            kept.append(log_post.copy())
    return rows, (kept, np.array(counts)) if keep else None


def aggregate(reps: list[list[dict]], truth: dict) -> list[dict]:
    table = []
    for i, inc_n in enumerate(np.cumsum(INCREMENTS)):
        comb = [r[i]["combined"] for r in reps]
        loc = [r[i]["local"] for r in reps]
        table.append({
            "n": int(inc_n),
            "combined": {
                "level_mae_pp": 100 * float(np.mean([abs(c["level"]["mean"] - truth["level"]) for c in comb])),
                "level_coverage": float(np.mean([c["level"]["covered"] for c in comb])),
                "level_width_pp": 100 * float(np.mean([c["level"]["hi"] - c["level"]["lo"] for c in comb])),
                "delta_coverage": float(np.mean([c["delta"]["covered"] for c in comb])),
                "a_coverage": float(np.mean([c["a"]["covered"] for c in comb])),
                "delta_sd": float(np.mean([c["delta"]["sd"] for c in comb])),
                "a_sd": float(np.mean([c["a"]["sd"] for c in comb])),
                "corr_delta_a": float(np.mean([c["corr_delta_a"] for c in comb])),
                "max_mass_on_grid_edge": float(np.max([c["mass_on_grid_edge"] for c in comb])),
            },
            "local": {
                "level_mae_pp": 100 * float(np.mean([abs(l["mean"] - truth["level"]) for l in loc])),
                "level_coverage": float(np.mean([l["covered"] for l in loc])),
                "level_width_pp": 100 * float(np.mean([l["hi"] - l["lo"] for l in loc])),
            },
        })
    return table


def plot(model: GridModel, kept: list[np.ndarray], truth: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    labels = ["prior (n = 0)"] + [f"n = {n}" for n in np.cumsum(INCREMENTS)]
    fig, axes = plt.subplots(1, len(kept), figsize=(3.2 * len(kept), 3.2), sharex=True, sharey=True)
    for ax, lp, lab in zip(axes, kept, labels):
        w = np.exp(lp - lp.max())
        ax.contourf(model.a, model.d, w, levels=8, cmap="Blues")
        ax.plot(truth["a"], truth["delta"], "o", color="#c0392b", ms=5)
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel("attenuation a")
    axes[0].set_ylabel("level shift δ")
    fig.suptitle("Joint posterior of (δ, a), replicate 0; red point = generating values", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--shares", type=Path, default=Path("transport_output/issp_segment_shares.csv"))
    parser.add_argument("--hyper", type=Path, default=None)
    parser.add_argument("--source", default="FI")
    parser.add_argument("--target", default="ES")
    parser.add_argument("--outcome", default="pay_higher_prices")
    parser.add_argument("--out", type=Path, default=Path("transport_output"))
    args = parser.parse_args()

    hyper_path = args.hyper or args.out / f"segment_transport_{args.target}_{args.outcome}.json"
    hyper = json.loads(hyper_path.read_text())
    summary = segment_summary(pd.read_csv(args.shares)).set_index(["country", "outcome"])
    src, tgt = summary.loc[(args.source, args.outcome)], summary.loc[(args.target, args.outcome)]

    model = GridModel(src, tgt, hyper)
    truth = model.truth(tgt)
    phase_a = model.summarise(model.log_prior, truth)

    rng = np.random.default_rng(SEED)
    reps, kept0, counts0 = [], None, None
    for r in range(REPLICATES):
        rows, extra = run(model, truth, rng, keep=(r == 0))
        reps.append(rows)
        if r == 0:
            kept0, counts0 = extra

    result = {
        "source": args.source, "target": args.target, "outcome": args.outcome,
        "settings": {"increments": INCREMENTS, "replicates": REPLICATES, "seed": SEED,
                     "grid": GRID, "half_width_sd": HALF_WIDTH_SD},
        "hyperparameters": {k: hyper[k] for k in ("a_mean", "a_sd", "delta_mean", "delta_sd")},
        "inputs": {"beta_source": model.beta_s, "level_source": model.p_s, "w_target": model.w},
        "truth": truth,
        "phase_a_prior_predictive": phase_a,
        "phase_b": aggregate(reps, truth),
    }
    stem = f"bvs_reference_{args.target}_{args.outcome}"
    (args.out / f"{stem}.json").write_text(json.dumps(result, indent=2))
    np.savez_compressed(args.out / f"{stem}_rep0.npz", delta=model.d, a=model.a,
                        log_post=np.stack(kept0), c_of_a=model.c,
                        counts=counts0)  # columns: y_low, m_low, y_high, m_high
    plot(model, kept0, truth, args.out / f"{stem}.png")

    pa = phase_a
    print(f"Truth ({args.target}): level {truth['level']:.3f}, delta* {truth['delta']:.3f}, a* {truth['a']:.3f}")
    print(f"Phase A: level {pa['level']['mean']:.3f} [{pa['level']['lo']:.3f}, {pa['level']['hi']:.3f}]"
          f" covered={pa['level']['covered']}; p_low {pa['p_low']['mean']:.3f}, p_high {pa['p_high']['mean']:.3f}")
    print("Phase B (mean over replicates):")
    print(f"{'n':>4} {'MAE comb':>9} {'cov comb':>9} {'MAE local':>10} {'cov local':>10}"
          f" {'cov a':>6} {'cov δ':>6} {'sd a':>6} {'sd δ':>6} {'corr':>6}")
    for row in result["phase_b"]:
        c, l = row["combined"], row["local"]
        print(f"{row['n']:>4} {c['level_mae_pp']:>9.2f} {c['level_coverage']:>9.2f} {l['level_mae_pp']:>10.2f}"
              f" {l['level_coverage']:>10.2f} {c['a_coverage']:>6.2f} {c['delta_coverage']:>6.2f}"
              f" {c['a_sd']:>6.3f} {c['delta_sd']:>6.3f} {c['corr_delta_a']:>6.2f}")
    print(f"Wrote {args.out / stem}.json / _rep0.npz / .png")


if __name__ == "__main__":
    main()
