# Confidence intervals for the mean under skewness

A reproducible, fixed-seed Monte Carlo study. The goal is to quantify how a classical Student-t mean interval and a nonparametric percentile-bootstrap mean interval behave on the same samples. This is an educational empirical comparison, not a new statistical method or a claim of universal superiority.

## Follow-up studies

- [Bootstrap interval comparison](bootstrap-interval-comparison/README.md): 60,000 interval records comparing five methods, including bootstrap-t and BCa, on fresh paired observations.

## Research question and protocol

Can standard nominal 95% intervals for the arithmetic mean retain coverage when the population is skewed and sample size is small?

The pre-specified design is in [PROTOCOL.md](PROTOCOL.md). We generated independent i.i.d. samples from N(0,1) and exp(N(0,1)), with exact means 0 and e^0.5 ≈ 1.64872127. The lognormal model has right skewness about 6.18. Each distribution was simulated at n=10, 30, and 100 with 2,000 observed samples per scenario. The two methods used exactly the same sampled observations, for a total of 12,000 samples and 24,000 interval records.

- **Student-t interval:** sample mean ± t_(n−1, 0.975) × sample standard deviation / sqrt(n), using sample variance denominator n−1.
- **Percentile bootstrap:** 999 resamples of n observations with replacement per observed sample; the 2.5th and 97.5th percentiles of the bootstrap means (linear quantile interpolation).
- **Coverage** is the fraction of the 2,000 intervals enclosing the known true population mean, including endpoints.
- **Monte Carlo uncertainty:** MCSE = sqrt(p_hat(1−p_hat)/2000). The approximate pointwise MC ranges shown are p_hat ± 1.96 MCSE, clipped to [0,1]. They quantify simulation uncertainty only, not uncertainty in the target mean or joint/multiplicity-adjusted intervals.
- **Lengths** are reported as mean and median of upper minus lower; units are the original observation scale. Population variance differs between the normal and lognormal, so cross-population lengths are not an efficiency comparison.

## Results

![Empirical coverage figure](results/coverage.svg)

| Distribution | n | Interval | Coverage | MCSE (pp) | Approx. 95% MC range | Mean length | Median length |
|---|---:|---|---:|---:|---:|---:|---:|
| normal | 10 | Student-t | 94.70% | 0.50 | 93.72%–95.68% | 1.383 | 1.362 |
| normal | 10 | Percentile bootstrap | 89.10% | 0.70 | 87.73%–90.47% | 1.125 | 1.110 |
| normal | 30 | Student-t | 94.00% | 0.53 | 92.96%–95.04% | 0.740 | 0.735 |
| normal | 30 | Percentile bootstrap | 92.60% | 0.59 | 91.45%–93.75% | 0.693 | 0.689 |
| normal | 100 | Student-t | 95.40% | 0.47 | 94.48%–96.32% | 0.395 | 0.395 |
| normal | 100 | Percentile bootstrap | 94.70% | 0.50 | 93.72%–95.68% | 0.387 | 0.386 |
| lognormal | 10 | Student-t | 84.45% | 0.81 | 82.86%–86.04% | 2.521 | 2.004 |
| lognormal | 10 | Percentile bootstrap | 80.75% | 0.88 | 79.02%–82.48% | 1.987 | 1.615 |
| lognormal | 30 | Student-t | 87.60% | 0.74 | 86.16%–89.04% | 1.432 | 1.254 |
| lognormal | 30 | Percentile bootstrap | 86.70% | 0.76 | 85.21%–88.19% | 1.320 | 1.165 |
| lognormal | 100 | Student-t | 92.20% | 0.60 | 91.02%–93.38% | 0.803 | 0.749 |
| lognormal | 100 | Percentile bootstrap | 92.40% | 0.59 | 91.24%–93.56% | 0.781 | 0.730 |

### Interpretation

- In the normal scenario, the Student-t interval has exact nominal coverage in theory under the stated independent normal model. The observed estimates (94.7%, 94.0%, 95.4%) are consistent with ordinary Monte Carlo variability around 95%. At n=10, the percentile interval covered only 89.1% and was shorter on average.
- In the lognormal scenario, with n=10, coverage was 84.45% for Student-t and 80.75% for percentile bootstrap. Both showed meaningful undercoverage, not just simulated noise; their approximate MC ranges exclude 95%. Merely choosing a nonparametric bootstrap does not guarantee nominal coverage.
- Coverage improved with larger n in both lognormal methods, but neither reached 95% in this experiment at n=100 (92.2% and 92.4%). The percentile method had shorter mean and median interval lengths across all six settings; shorter is not automatically better when coverage is inadequate.
- Paired comparisons (bootstrap minus t) were −5.6, −1.4, −0.7 percentage points in normal n=10,30,100; −3.7, −0.9, +0.2 points in lognormal. The last paired approximate 95% MC range was −0.216 to +0.616 pp, so the slight positive difference is not clearly distinguishable from simulation fluctuation. Paired MCSE and ranges are in [results/paired_differences.csv](results/paired_differences.csv).

### Limitations

Only two fixed data-generating processes, three sample sizes and two procedures are compared. These results depend on the specified skewness, sample sizes and finite bootstrap resampling count. They do not establish superiority for other distributions (including more extreme tails, mixtures, or dependent observations). No claims are made about bootstrap-t, BCa, log-scale parametric intervals, or transformations; their estimands and assumptions require separate treatment. Monte Carlo error bars are approximate, pointwise, and do not adjust for comparisons. Fixed seed ensures a reproducible result, not elimination of simulation uncertainty. This is independent implementation of elementary known methods, not an assertion of original statistical theory.

## Reproduce

Requirements: Python 3.12, NumPy 2.5.5, SciPy 1.18.1 (see pinned requirements). No external data, network APIs or model calls are used. The only randomness is generated locally with NumPy PCG64 and independent sample/resampling streams from the fixed SeedSequence design. Use an isolated virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m unittest -v
python simulate.py --output results
python audit.py
python make_plot.py
```

The documented run used macOS arm64, Python 3.12.15, NumPy 2.5.5 and SciPy 1.18.1. The simulation took about 4.8 seconds wall-clock under single-thread limits; results were audited from raw rows. Environment metadata is recorded in `results/metadata.json`. Results should reproduce in the specified versions; floating-point libraries and platform math can differ at negligible precision. Small alternate configurations are available via `--reps`, `--resamples`, `--seed`, and `--batch`; audit.py is tailored to the protocol defaults. The standalone `t_interval(x, alpha)` helper also accepts non-protocol confidence levels where its Student-t upper-tail probability and finite interval can be resolved numerically. It uses the direct survival quantile for those levels rather than subtracting a tiny tail from one; unresolved numerical tails are rejected explicitly. Constant samples retain point intervals. The protocol's nominal 0.05 calculation and frozen simulation results are unchanged. The historical SHA256SUMS preserves the [original study snapshot](https://github.com/iiankitsingh/mean-ci-under-skewness/tree/49a4409abb79edcddd2239aefb42a1c2fbbf1c63); subsequent helper/tests and follow-up README changes do not rewrite that manifest.

### Optional strict saved-report audit

For the original fixed protocol, check the archived result tables without rerunning the simulation or modifying any result files (standard-library Python 3.12 only):

```bash
python3 audit_strict.py
python3 -m unittest -v test_audit_strict.py
```

This adds exact unique population × sample-size × method × replicate coverage (24,000 interval records, 12 distinct summary groups and six distinct paired groups), checks the known normal/lognormal arithmetic means, paired repetition counts, and fixed protocol metadata, and then runs the unchanged original independent numerical audit. Use `--results /path/to/fresh-output` to check a separate complete fixed-protocol replay. The fixed lognormal mean permits one floating-point ULP to accommodate platform rounding of `exp(0.5)`; normal mean must equal zero. The original audit's numerical tolerances remain unchanged. Python `-O` is not supported by this check. Eleven regression tests include incomplete/duplicate group tables, incorrect means/repetitions/metadata and an unchanged numerical-error check. Temporary test copies only; historical `SHA256SUMS`, original audit and frozen results remain unchanged.

This proves report consistency with the preset keys and independent reported arithmetic, not the authenticity of saved observations, bitwise equivalence of different numerical libraries/platforms, or fresh simulation replication. The original snapshot manifest still refers to its historical Git commit linked above. A Linux Python 3.12.16 replay using the pinned NumPy/SciPy versions passed with identical group IDs, replicate IDs and coverage flags, numerical differences at most approximately 7.11e-15 and only platform/interpreter metadata differences; it was not byte-identical to the frozen Mac results.

**Independent Mac check (27 December 2026):** all 11 strict audit regressions and 10 current simulation tests passed. A full separate 24,000-interval replay in the pinned Apple silicon environment passed the strict audit and matched all three archived CSV files and metadata byte-for-byte. All 13 original manifest entries were verified at the original Git commit; the historical results, protocol, and numerical audit remain unchanged.

## Project files

- `PROTOCOL.md`: design fixed before simulation.
- `simulate.py`: vectorized sampling, interval algorithms, summaries and paired uncertainty.
- `test_simulate.py`: eight focused tests of known means and quantile, manual t calculation, degenerate and independently constructed bootstrap intervals, seed/batch consistency, coverage and invalid inputs.
- `audit.py`: independently recomputes coverage, interval lengths, Monte Carlo uncertainty and paired comparisons from all 24,000 raw interval records.
- `make_plot.py`: regenerates the SVG plot from summary CSV.
- `results/replicate_intervals.csv`: 24,000 raw interval results; `summary.csv`, `paired_differences.csv`, `metadata.json`: analysis outputs.
- `results/coverage.svg`: coverage figure with Monte Carlo uncertainty bars.

## Attribution

Prepared with automated statistical coding assistance; this is a private research artifact, not a peer-reviewed publication.

### Follow-up: serial dependence and interval coverage

[Stationary AR(1) interval comparison](dependence-interval-comparison/README.md) compares IID t, Bartlett HAC, circular block bootstrap and exact Gaussian known-covariance intervals in 24,000 analyzed synthetic series (132,000 intervals). Strongly correlated Gaussian n=240: naive 33.90%, longer HAC 77.45%, longer block bootstrap 76.20%, analytic oracle 94.60% coverage. Seven tests, independent record audit and Mac replay verified; roundoff-only numeric differences documented. Fixed simulated settings, not a universal inference recommendation.

### Follow-up: unequal-probability observation

[Finite-population selection](finite-population-selection/README.md) evaluates 40,000 synthetic grouped sample vectors and 280,000 independently reconstructed intervals across four fixed known-probability designs. Exact HT moments, independent binomial lattice checks, seven tests and Mac replay passed; numerical output variations were roundoff only. Oracle inclusion assumptions are not available in general, deterministic bounds are not nominal confidence intervals, and no real survey or policy inference is claimed.

### Follow-up: simultaneous coverage of correlated normal means

[Simultaneous family coverage](simultaneous-family-coverage/README.md) compares nominal marginal, Bonferroni and Šidák Student-t intervals over 180,000 fixed synthetic Gaussian datasets with 2, 5 or 10 correlated outcomes. Ten independent outcomes achieved 59.710% ordinary family coverage despite 94.961% marginal coverage; adjusted family coverage was 95.030% and 94.930%, at wider individual intervals. Five controls, independent 540,000 family-method decisions and 3,060,000 marginal-method decisions, nine theoretical independence controls and byte-identical full Linux and Apple M1 replay. Fixed educational simulation only, no universal or applied decision claim.
