"""Segment-level shares of the ISSP proxy outcomes, for the Dynestyx deep dive.

The sequential-updating example needs, for each country and proxy outcome, the
share of Y = 1 within each segment of the transfer-model predictors (for
example high versus low environmental worry). With the national share alone
the level shift and the attenuation of the transfer model cannot be told
apart; segment shares identify both.

Only aggregates are written: no respondent-level rows. Cells with fewer than
--min-n respondents are suppressed (share set to missing).

Segments follow backtest_transfer.segments: x_j = 1 versus x_j = 0, and for
env_worry above versus at or below the scale midpoint.

Usage
-----
    python segment_shares.py --issp metadata/ZA7650_v2-0-0.dta --out transport_output

Output (in --out):
    issp_segment_shares.csv   country, outcome, predictor, segment (1 / 0),
                              n (respondents), n_yes (unweighted count of Y = 1),
                              weighted_share, se (Kish effective n),
                              weight_sum, n_eff

A weighted share times n is not a binomial count. n and n_yes are the real
counts; weighted_share and n_eff are the design-based estimate and its size.

Each predictor gives a separate (marginal) split of the same respondents: the
five splits of one country and outcome must not be used together as
independent observations.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from transport_issp import OUTCOMES, PREDICTORS, design

MIN_N = 30


def segment_mask(values: pd.Series, predictor: str) -> pd.Series:
    """True for the 'on' segment, as in backtest_transfer.segments."""
    return values > 0 if predictor == "env_worry" else values == 1


def weighted_cell(y: np.ndarray, w: np.ndarray) -> tuple[float, float, float]:
    """Weighted share, its SE with Kish effective sample size, and that size."""
    p = float(np.average(y, weights=w))
    n_eff = float(w.sum() ** 2 / np.sum(w**2))
    return p, float(np.sqrt(p * (1 - p) / n_eff)), n_eff


def segment_table(data: pd.DataFrame, min_n: int = MIN_N) -> pd.DataFrame:
    rows = []
    for country, part in data.groupby("country", sort=True):
        for outcome in OUTCOMES:
            for predictor in PREDICTORS:
                sub = part[[outcome, predictor, "weight"]].dropna()
                on = segment_mask(sub[predictor], predictor)
                for seg, mask in ((1, on), (0, ~on)):
                    cell = sub[mask]
                    n = len(cell)
                    if n >= min_n:
                        y, w = cell[outcome].to_numpy(), cell["weight"].to_numpy()
                        p, se, n_eff = weighted_cell(y, w)
                        n_yes, w_sum = int(y.sum()), float(w.sum())
                    else:
                        p = se = n_eff = w_sum = np.nan
                        n_yes = pd.NA
                    rows.append({"country": country, "outcome": outcome,
                                 "predictor": predictor, "segment": seg,
                                 "n": n, "n_yes": n_yes, "weighted_share": p,
                                 "se": se, "weight_sum": w_sum, "n_eff": n_eff})
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--issp", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("transport_output"))
    parser.add_argument("--min-n", type=int, default=MIN_N)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    data = design(pd.read_stata(args.issp, convert_categoricals=False))
    table = segment_table(data, args.min_n)
    path = args.out / "issp_segment_shares.csv"
    table.to_csv(path, index=False)

    es = table[(table.country == "ES") & (table.predictor == "env_worry")]
    print(f"Wrote {path}: {len(table)} rows, {table.country.nunique()} countries, "
          f"{int(table.weighted_share.isna().sum())} suppressed cells (n < {args.min_n})")
    print("\nSpain, env_worry segments (1 = worried above midpoint):")
    print(es[["outcome", "segment", "n", "n_yes", "weighted_share", "n_eff"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
