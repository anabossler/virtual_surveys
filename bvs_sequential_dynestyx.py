"""Sequential BVS update with a Dynestyx particle filter, checked against the grid reference.

The unknown transfer parameters z = [delta, a] are treated as a static
augmented state. Each survey batch k is one time step; its observation is the
pair of counts (y_low, y_high) of Y = 1 among (m_low, m_high) respondents:

    y_low  ~ Binomial(m_low,  Phi(c(a) + delta))
    y_high ~ Binomial(m_high, Phi(c(a) + delta + a * beta_s))

c(a) is the calibrated intercept of segment_transport.py, interpolated from the
reference grid. Inputs are the outputs of bvs_sequential_reference.py for the
same target and outcome (prior hyperparameters, beta_s, c(a), and the batch
counts of replicate 0), so the filter sees exactly the data of the reference.

Three runs:
    is          no state noise and no resampling: importance sampling from the
                prior, the exact target for static parameters
    jitter      random-walk noise (SD --jitter) on z and resampling at ESS < 70%,
                the usual particle-filter treatment of static parameters; the
                noise changes the model, so its effect is reported
    online      the 'is' filter driven one batch at a time with
                compute_cuthbert_filter_update (no refitting on earlier batches)

For each run and batch: posterior mean and SD of delta and a, their
differences from the reference in units of the reference SD, and the ESS.

Run in the Dynestyx environment:
    uv run python bvs_sequential_dynestyx.py \
        --reference ~/Desktop/virtual_surveys/transport_output/bvs_reference_ES_pay_higher_prices
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import numpyro.distributions as dist
from jax.scipy.stats import norm as jnorm

import dynestyx as dsx
from dynestyx import DynamicalModel

jax.config.update("jax_enable_x64", True)

N_PARTICLES = 20_000
JITTER_SD = 0.01
SEED = 0


def build_model(hyper: dict, beta_s: float, a_grid, c_grid, m_counts, jitter: float | None):
    a_grid, c_grid = jnp.asarray(a_grid), jnp.asarray(c_grid)
    m_counts = jnp.asarray(m_counts, dtype=jnp.float64)  # (K, 2): m_low, m_high

    def observation(x, u, t):  # x = augmented state [delta, a]
        delta, a = x[..., 0], x[..., 1]
        c = jnp.interp(a, a_grid, c_grid)
        p_low = jnorm.cdf(c + delta)
        p_high = jnorm.cdf(c + delta + a * beta_s)
        probs = jnp.clip(jnp.stack([p_low, p_high], axis=-1), 1e-12, 1 - 1e-12)
        k = jnp.asarray(t).astype(jnp.int32) - 1
        return dist.Binomial(total_count=m_counts[k], probs=probs).to_event(1)

    identity = lambda x, u, t_now, t_next: x
    if jitter is None:
        evolution = dsx.DeterministicStateEvolution(F=identity)
    else:
        evolution = dsx.GaussianStateEvolution(F=identity, cov=jitter**2 * jnp.eye(2))

    mean = jnp.array([hyper["delta_mean"], hyper["a_mean"]])
    sd = jnp.array([hyper["delta_sd"], hyper["a_sd"]])
    return DynamicalModel(
        initial_condition=dist.MultivariateNormal(mean, jnp.diag(sd**2)),
        state_evolution=evolution,
        observation_model=observation,
    )


def weighted_summary(particles: np.ndarray, log_w: np.ndarray) -> dict:
    w = np.exp(log_w - log_w.max())
    w /= w.sum()
    mean = w @ particles
    sd = np.sqrt(w @ (particles - mean) ** 2)
    return {"delta_mean": float(mean[0]), "a_mean": float(mean[1]),
            "delta_sd": float(sd[0]), "a_sd": float(sd[1]),
            "ess": float(1.0 / np.sum(w**2))}


def reference_summaries(ref: np.lib.npyio.NpzFile) -> list[dict]:
    d, a = ref["delta"], ref["a"]
    D, A = np.meshgrid(d, a, indexing="ij")
    out = []
    for lp in ref["log_post"][1:]:  # skip the prior
        w = np.exp(lp - lp.max())
        w /= w.sum()
        md, ma = (w * D).sum(), (w * A).sum()
        out.append({"delta_mean": float(md), "a_mean": float(ma),
                    "delta_sd": float(np.sqrt((w * (D - md) ** 2).sum())),
                    "a_sd": float(np.sqrt((w * (A - ma) ** 2).sum()))})
    return out


def run_batch(model, obs_times, obs_values, config) -> list[dict]:
    with dsx.Filter(filter_config=config):
        post = dsx.condition("bvs", model, obs_times=obs_times, obs_values=obs_values)
    particles = np.asarray(post.states.particles)  # (K, N, 2)
    log_w = np.asarray(post.states.log_weights)  # (K, N)
    return [weighted_summary(particles[k], log_w[k]) for k in range(len(obs_times))]


def run_online(model, obs_times, obs_values, config, key) -> list[dict]:
    from dynestyx.inference.integrations.cuthbert.discrete_filter import (
        build_cuthbert_filter,
        compute_cuthbert_filter_update,
    )

    filter_obj, _ = build_cuthbert_filter(model, config, key=key, want_parallel=False)
    state, rows = None, []
    for k in range(len(obs_times)):
        key, sub = jr.split(key)
        t_prev = obs_times[0] - 1.0 if k == 0 else obs_times[k - 1]
        state = compute_cuthbert_filter_update(
            model, filter_obj, state, sub, y=obs_values[k], u=None,
            t=obs_times[k], t_prev=t_prev,
        )  # uses batch k only; earlier batches live in `state`
        rows.append(weighted_summary(np.asarray(state.particles), np.asarray(state.log_weights)))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--reference", type=Path, required=True,
                        help="path stem of the reference outputs (without .json / _rep0.npz)")
    parser.add_argument("--particles", type=int, default=N_PARTICLES)
    parser.add_argument("--jitter", type=float, default=JITTER_SD)
    args = parser.parse_args()

    meta = json.loads(Path(f"{args.reference}.json").read_text())
    ref = np.load(f"{args.reference}_rep0.npz")
    hyper, beta_s = meta["hyperparameters"], meta["inputs"]["beta_source"]
    counts = ref["counts"]  # y_low, m_low, y_high, m_high
    obs_values = jnp.asarray(counts[:, [0, 2]], dtype=jnp.float64)
    m_counts = counts[:, [1, 3]]
    obs_times = jnp.arange(1.0, len(counts) + 1.0)
    ref_rows = reference_summaries(ref)

    key = jr.PRNGKey(SEED)
    runs = {}
    is_model = build_model(hyper, beta_s, ref["a"], ref["c_of_a"], m_counts, jitter=None)
    is_cfg = dsx.configs.PFConfig(n_particles=args.particles, ess_threshold_ratio=0.0,
                                  crn_seed=jr.PRNGKey(SEED), record_filtered_particles=True,
                                  record_filtered_log_weights=True)
    runs["is"] = run_batch(is_model, obs_times, obs_values, is_cfg)
    jit_model = build_model(hyper, beta_s, ref["a"], ref["c_of_a"], m_counts, jitter=args.jitter)
    jit_cfg = dsx.configs.PFConfig(n_particles=args.particles, ess_threshold_ratio=0.7,
                                   crn_seed=jr.PRNGKey(SEED + 1), record_filtered_particles=True,
                                   record_filtered_log_weights=True)
    runs["jitter"] = run_batch(jit_model, obs_times, obs_values, jit_cfg)
    runs["online"] = run_online(is_model, obs_times, obs_values, is_cfg, jr.PRNGKey(SEED + 2))

    n_cum = np.cumsum(m_counts.sum(axis=1))
    print(f"{meta['target']} / {meta['outcome']}: {args.particles} particles, jitter SD {args.jitter}")
    print("z = (mean - reference mean) / reference SD;  r = SD / reference SD")
    print(f"{'run':>7} {'n':>4} {'δ mean':>8} {'a mean':>8} {'z δ':>6} {'z a':>6} {'r δ':>5} {'r a':>5} {'ESS':>7}")
    table = []
    for k, ref_k in enumerate(ref_rows):
        print(f"{'ref':>7} {n_cum[k]:>4} {ref_k['delta_mean']:>8.3f} {ref_k['a_mean']:>8.3f}")
        for name, rows in runs.items():
            r = rows[k]
            zd = (r["delta_mean"] - ref_k["delta_mean"]) / ref_k["delta_sd"]
            za = (r["a_mean"] - ref_k["a_mean"]) / ref_k["a_sd"]
            rd, ra = r["delta_sd"] / ref_k["delta_sd"], r["a_sd"] / ref_k["a_sd"]
            print(f"{name:>7} {n_cum[k]:>4} {r['delta_mean']:>8.3f} {r['a_mean']:>8.3f}"
                  f" {zd:>6.2f} {za:>6.2f} {rd:>5.2f} {ra:>5.2f} {r['ess']:>7.0f}")
            table.append({"run": name, "n": int(n_cum[k]), **r, "z_delta": zd, "z_a": za,
                          "sd_ratio_delta": rd, "sd_ratio_a": ra})
    out = Path(f"{args.reference}_dynestyx.json")
    out.write_text(json.dumps({"particles": args.particles, "jitter_sd": args.jitter,
                               "reference": ref_rows, "runs": table}, indent=2))
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
