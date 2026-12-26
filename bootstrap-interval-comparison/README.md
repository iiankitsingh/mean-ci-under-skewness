# Does studentizing a bootstrap interval improve mean coverage under skewness?

An independent follow-up to the [mean confidence intervals study](../README.md), using a fresh fixed seed and the same two known-mean populations. This is a finite-sample Monte Carlo comparison of established methods, not a new confidence interval or peer-reviewed article. All five methods use the same observed data and the four bootstrap methods share identical resamples within each dataset.

## Method

We simulate 2,000 independent samples at each of n=10, 30 and 100, from N(0,1) and exp(N(0,1)), with 999 bootstrap draws per sample. The exact population means are 0 and exp(1/2). Compare Student-t, percentile, basic/reverse percentile, studentized bootstrap-t and bias-corrected accelerated (BCa) intervals. Definitions, treatment of invalid draws, and analysis were specified [before computation](PROTOCOL.md). There are 12,000 sampled datasets, 11,988,000 bootstrap resamples shared across the bootstrap methods, and 60,000 interval records.

## Results

Empirical 95% nominal coverage (percent) on paired data:

| Population | n | Student-t | Percentile | Basic | Bootstrap-t | BCa |
|---|---:|---:|---:|---:|---:|---:|
| Normal | 10 | 95.00 | 89.95 | 89.80 | 94.55 | 90.00 |
| Normal | 30 | 95.25 | 93.90 | 93.85 | 95.05 | 93.55 |
| Normal | 100 | 94.90 | 94.25 | 94.15 | 94.70 | 94.45 |
| Lognormal | 10 | 83.00 | 79.00 | 75.50 | 89.35 | 81.40 |
| Lognormal | 30 | 88.45 | 87.95 | 85.45 | 92.30 | 89.10 |
| Lognormal | 100 | 92.40 | 92.70 | 91.10 | 94.25 | 92.40 |

For the lognormal population, bootstrap-t increases empirical coverage versus classical Student-t by 6.35, 3.85 and 1.85 percentage points at n=10, 30 and 100. The corresponding paired approximate 95% Monte Carlo uncertainty ranges are [5.18, 7.52], [2.76, 4.94] and [0.87, 2.83] pp. They concern Monte Carlo estimation of coverage differences under the simulated design, not uncertainty in a real-world population mean, and are unadjusted for multiplicity.

This improvement has a cost: at lognormal n=10, median bootstrap-t interval length is 2.608 rather than 1.952 for Student-t (about 34% longer); the 89.35% coverage is still below the 95% target. Basic intervals and BCa do not show strong consistent improvements in these scenarios. Under normality the classical Student-t interval has exact theoretical 95% coverage, so the observed good performance here is expected. There were no invalid intervals, dropped bootstrap-t draws or clipped BCa ranks in the default continuous-data run. The regression controls cover degenerate draws explicitly.

All observations are synthetic i.i.d. draws; only two distributions, three sample sizes, and one bootstrap count were considered. Do not generalize to dependent data, different tail behaviour, or unknown real-world distributions. No superiority claim outside the tested setups. Estimate coverage and interval length together; neither a higher estimated coverage alone nor shorter length alone establishes a preferred method.

## Reproduce

The same environment as the parent study is used (Python 3.12.15, NumPy 2.5.5, SciPy 1.18.1). Install the parent's pinned requirements in an isolated environment if needed. No third-party data or model calls. Set single-thread BLAS limits to minimize resource use.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python compare.py --out fresh-results
python audit.py fresh-results
python -m unittest -v
```

[Raw records](results/intervals.csv), [summary](results/summary.csv) and [paired comparisons](results/paired.csv). Six unit tests including a separately implemented exhaustive 4^4 bootstrap fixture, all raw interval summaries and all paired contrasts independently checked. A second full run reproduced CSV results byte-for-byte. Prepared with automated development assistance; no new license grant or external data redistribution.
