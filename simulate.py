"""Reproducible Monte Carlo comparison of confidence intervals for a mean."""
from __future__ import annotations

import argparse
import csv
import json
import math
import platform
from pathlib import Path

import numpy as np
import scipy
from scipy.stats import t

SEED = 20261226
POPULATIONS = {"normal": (1, 0.0), "lognormal": (2, math.exp(0.5))}
SIZES = (10, 30, 100)
METHODS = ("student_t", "percentile_bootstrap")


def samples(population: str, n: int, reps: int, rng: np.random.Generator) -> np.ndarray:
    """Draw i.i.d. samples from a fixed distribution of known mean."""
    if population not in POPULATIONS or n < 2 or reps < 1:
        raise ValueError("Unknown population or invalid sample size/repetitions")
    values = rng.standard_normal((reps, n))
    return values if population == "normal" else np.exp(values)


def validate_sample(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or x.shape[0] < 1 or x.shape[1] < 2 or not np.isfinite(x).all():
        raise ValueError("Expected a finite matrix of nonempty samples, each of size >= 2")
    return x


def t_interval(x: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """Two-sided Student-t interval for 0 < alpha < 1.

    Non-protocol levels use the upper-tail quantile directly. If that tail
    or the resulting finite interval cannot be resolved numerically, raise
    rather than returning an invalid interval.
    """
    x = validate_sample(x)
    if not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    n = x.shape[1]
    if alpha == 0.05:
        center = x.mean(axis=1)
        # Preserve the exact nominal calculation used in the frozen study.
        halfwidth = t.ppf(1 - alpha / 2, n - 1) * x.std(axis=1, ddof=1) / math.sqrt(n)
        return np.column_stack((center - halfwidth, center + halfwidth))
    constant = np.all(x == x[:, :1], axis=1)
    if np.all(constant):
        return np.column_stack((x[:, 0], x[:, 0]))
    center = x[:, 0].copy()
    scale = np.zeros(len(x))
    center[~constant] = x[~constant].mean(axis=1)
    scale[~constant] = x[~constant].std(axis=1, ddof=1)
    if (not np.isfinite(center).all() or not np.isfinite(scale).all()
            or np.any(scale[~constant] == 0)):
        raise ValueError("Sample statistics are outside numerical range")
    tail = alpha / 2
    if tail == 0:
        raise ValueError("alpha is too small to represent its half-tail probability")
    critical = t.isf(tail, n - 1)
    # The inverse survival function avoids cancellation in 1 - tail, but
    # some extreme levels are still outside reliable numerical resolution.
    if (not math.isfinite(critical) or critical < 0
            or not math.isclose(t.sf(critical, n - 1), tail, rel_tol=1e-7, abs_tol=0)):
        raise ValueError("Student-t critical tail is not numerically resolved")
    halfwidth = critical * scale / math.sqrt(n)
    result = np.column_stack((center - halfwidth, center + halfwidth))
    if not np.isfinite(result).all():
        raise ValueError("Student-t interval is outside numerical range")
    return result


def bootstrap_interval(
    x: np.ndarray, rng: np.random.Generator, resamples: int = 999,
    batch: int = 20, alpha: float = 0.05,
) -> np.ndarray:
    x = validate_sample(x)
    if resamples < 2 or batch < 1 or not 0 < alpha < 1:
        raise ValueError("Invalid resamples, batch size, or alpha")
    reps, n = x.shape
    output = np.empty((reps, 2))
    # Bound temporary arrays by batch * resamples * n instead of reps.
    for start in range(0, reps, batch):
        stop = min(start + batch, reps)
        draws = rng.integers(0, n, size=(stop - start, resamples, n), dtype=np.int64)
        resampled_means = x[start:stop, None, :][np.arange(stop - start)[:, None, None],
                                                 0, draws].mean(axis=2)
        output[start:stop] = np.quantile(
            resampled_means, [alpha / 2, 1 - alpha / 2], axis=1, method="linear"
        ).T
    return output


def scenario(population: str, n: int, reps: int, resamples: int, seed: int,
             batch: int = 20) -> tuple[float, dict[str, np.ndarray]]:
    if population not in POPULATIONS:
        raise ValueError("Unknown population")
    code, mean = POPULATIONS[population]
    sample_seed, bootstrap_seed = np.random.SeedSequence([seed, code, n]).spawn(2)
    x = samples(population, n, reps, np.random.Generator(np.random.PCG64(sample_seed)))
    return mean, {
        "student_t": t_interval(x),
        "percentile_bootstrap": bootstrap_interval(
            x, np.random.Generator(np.random.PCG64(bootstrap_seed)), resamples, batch
        ),
    }


def covered(interval: np.ndarray, truth: float) -> np.ndarray:
    return (interval[:, 0] <= truth) & (truth <= interval[:, 1])


def summarize(interval: np.ndarray, truth: float) -> dict[str, float | int]:
    hit = covered(interval, truth)
    p = float(hit.mean())
    se = math.sqrt(p * (1 - p) / len(hit))
    lengths = interval[:, 1] - interval[:, 0]
    return {"repetitions": len(hit), "covered": int(hit.sum()), "coverage": p,
            "coverage_mcse": se, "mc95_lower": max(0.0, p - 1.96 * se),
            "mc95_upper": min(1.0, p + 1.96 * se),
            "mean_length": float(lengths.mean()), "median_length": float(np.median(lengths))}


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(out: Path, reps: int, resamples: int, seed: int, batch: int) -> None:
    if reps < 2 or resamples < 2 or seed < 0 or batch < 1:
        raise ValueError("Require reps>=2, resamples>=2, seed>=0 and batch>=1")
    out.mkdir(parents=True, exist_ok=True)
    raw, summary, differences = [], [], []
    for population in POPULATIONS:
        for n in SIZES:
            true_mean, intervals = scenario(population, n, reps, resamples, seed, batch)
            for method in METHODS:
                values = intervals[method]
                hit = covered(values, true_mean)
                summary.append({"population": population, "n": n, "method": method,
                                "true_mean": true_mean, **summarize(values, true_mean)})
                for i, (lower, upper) in enumerate(values):
                    raw.append({"population": population, "n": n, "replicate": i + 1,
                                "method": method, "true_mean": true_mean,
                                "lower": float(lower), "upper": float(upper),
                                "covered": int(hit[i]), "length": float(upper - lower)})
            # Same sample for both methods: use paired, not independent, MCSE.
            d = (covered(intervals["percentile_bootstrap"], true_mean).astype(float)
                 - covered(intervals["student_t"], true_mean).astype(float))
            delta, se = float(d.mean()), float(d.std(ddof=1) / math.sqrt(reps))
            differences.append({"population": population, "n": n, "repetitions": reps,
                                "bootstrap_minus_t_coverage": delta, "paired_mcse": se,
                                "mc95_lower": max(-1.0, delta - 1.96 * se),
                                "mc95_upper": min(1.0, delta + 1.96 * se)})
    write_csv(out / "replicate_intervals.csv", raw)
    write_csv(out / "summary.csv", summary)
    write_csv(out / "paired_differences.csv", differences)
    metadata = {"master_seed": seed, "generator": "numpy.random.Generator(PCG64)",
                "seed_scheme": "SeedSequence([master_seed, population_id, n]).spawn(2)",
                "population_ids": {p: v[0] for p, v in POPULATIONS.items()},
                "true_means": {p: v[1] for p, v in POPULATIONS.items()},
                "sample_sizes": list(SIZES), "repetitions": reps, "bootstrap_resamples": resamples,
                "bootstrap_batch": batch, "nominal_coverage": 0.95,
                "quantile_method": "linear", "numpy": np.__version__, "scipy": scipy.__version__,
                "python": platform.python_version(), "platform": platform.system(),
                "machine": platform.machine(), "results_rows": len(raw)}
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--reps", type=int, default=2000)
    parser.add_argument("--resamples", type=int, default=999)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--batch", type=int, default=20)
    args = parser.parse_args()
    run(args.output, args.reps, args.resamples, args.seed, args.batch)


if __name__ == "__main__":
    main()
