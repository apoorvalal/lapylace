"""Run with uv run python benchmarks/glm.py from the repository root."""

from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from timeit import repeat

import numpy as np
import pandas as pd

import lapylace as lp


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=2000)
    parser.add_argument("--draws", type=int, default=300)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--family", choices=["gaussian", "bernoulli"], default="gaussian")
    parser.add_argument("--lean", action="store_true")
    args = parser.parse_args()
    rng = np.random.default_rng(43)
    x = rng.normal(size=(args.rows, 4))
    eta = x @ np.array([0.4, -0.3, 0.2, 0.1])
    df = pd.DataFrame(x, columns=list("abcd"))
    if args.family == "gaussian":
        df["y"] = rng.normal(eta)
    else:
        df["y"] = rng.binomial(1, 1 / (1 + np.exp(-eta)))
    kwargs = {"generated_quantities": False} if args.lean else {}
    formula = "y ~ a + b + c + d"
    family = getattr(lp, args.family)()
    # Keep compilation outside the timed loop. Include CSV parsing in fit time.
    lp.stan_glm(formula, df, family=family, **kwargs)
    times = []
    with TemporaryDirectory() as output:
        for run in range(args.runs):
            directory = Path(output) / str(run)
            directory.mkdir()
            start = perf_counter()
            fit = lp.stan_glm(
                formula, df, family=family, output_dir=str(directory), chains=1,
                seed=123, iter_warmup=200, iter_sampling=args.draws,
                show_progress=False, **kwargs,
            )
            fit.beta_draws()
            times.append(perf_counter() - start)
        size = sum(Path(path).stat().st_size for path in fit.result.runset.csv_files)
        print(f"Fit through first beta draw extraction: {median(times):.3f} s")
        print(f"CSV: {size:,} bytes")
        for rows in (10, args.rows):
            data = df.head(rows)
            timings = repeat(lambda: fit.posterior_epred(data), number=5, repeat=5)
            print(f"posterior_epred ({rows} rows): {median(timings) * 200:.3f} ms")


if __name__ == "__main__":
    main()
