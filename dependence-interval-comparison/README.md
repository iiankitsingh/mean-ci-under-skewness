# Confidence intervals for mean estimates under serial dependence

A companion to the parent [confidence interval study](../README.md), which examined IID skewness. The new question is whether a nominal 95% mean interval retains coverage when consecutive measurements are positively correlated. We compare naive independent-observation Student-t intervals with Bartlett HAC and circular block percentile bootstrap intervals using stationary Gaussian AR(1) and its exponentiated lognormal transform. The methods and all simulation settings were fixed before outcomes. This is a known-truth finite-sample methodological exercise, not a novel theorem, a real-world causal conclusion, or a universal choice of estimator.

![Coverage under serial dependence](results/coverage.svg)

## Results

The precise Gaussian known-covariance benchmark reaches approximately its theoretical 95% coverage in all six simulated Gaussian settings (94.60–95.15%). Treating positively correlated data as independent instead performs badly: at latent phi=0.9 the ordinary t interval covers around one-third of series, even with n=240. Wider fixed bandwidths/blocks recover some, but not all, missing coverage.

| Distribution | phi | n | Naive IID t | HAC, longer L | Circular bootstrap, longer L |
|---|---:|---:|---:|---:|---:|
| Gaussian | 0.5 | 60 | 73.70% | 87.95% | 86.80% |
| Gaussian | 0.5 | 240 | 74.55% | 92.45% | 91.80% |
| Gaussian | 0.9 | 60 | 31.10% | 61.95% | 60.10% |
| Gaussian | 0.9 | 240 | 33.90% | 77.45% | 76.20% |
| Lognormal | 0.5 | 60 | 74.35% | 82.40% | 81.80% |
| Lognormal | 0.5 | 240 | 78.70% | 90.65% | 90.20% |
| Lognormal | 0.9 | 60 | 31.65% | 58.35% | 55.45% |
| Lognormal | 0.9 | 240 | 35.05% | 73.85% | 73.15% |

Rounded percentages, exact counts and Wilson simulation intervals in [summary.csv](results/summary.csv). Under independence (phi=0), Gaussian IID t retains about 95% coverage at both sizes; the longer block/HAC intervals are actually worse (e.g., Gaussian n=60, 90.5% HAC versus 95.0% IID). Thus accommodating dependence indiscriminately need not improve finite-sample coverage. In the strongly correlated Gaussian n=240 setting, the true mean SD is 0.276 versus the independent reference 1/sqrt(240)=0.0645, a ~4.3-fold difference. The Gaussian known-covariance interval's mean width is 1.081 versus 0.244 for naive t, 0.702 for longer HAC, and 0.691 for longer block bootstrap. Shorter intervals are not necessarily preferable. The exact known-covariance benchmark is intentionally infeasible in normal empirical settings because it assumes the model and covariance are known.

## Design

[PROTOCOL.md](PROTOCOL.md) freezes the design (exactly 12,000 independent latent series, and 24,000 analyzed series using paired Gaussian/lognormal transformations; 132,000 interval records). Phi is 0, 0.5 or 0.9, n is 60 or 240, 2,000 replicates per latent scenario. Stationary initialization uses X_0~N(0,1), X_t=phi X_(t-1)+sqrt(1-phi²) epsilon_t. Lognormal transform exp(X) has exact mean exp(0.5). The two block lengths are 4/8 for n=60 and 7/14 for n=240; HAC lag equals L−1, Bartlett weights; the estimator uses centered autocovariances divided by n and an n/(n−1) variance correction. Block percentile intervals use 499 circular block samples, truncating the last block so each bootstrap sample is exactly n long. The same random starts are used across the paired transformations. The exact Gaussian sampling variance is the sum of all covariance-matrix entries divided by n²: cov at lag k is phi^k. For exp(X), the analytic covariance is e(exp(phi^k)−1); this gives the exact variance of the mean but not a normally distributed mean, so no exact-coverage normal oracle is reported for lognormal.

All methods use identical observations in each scenario; paired coverage gains and losses are reported in [paired.csv](results/paired.csv). Monte Carlo uncertainty is quantified via MCSE and pointwise Wilson intervals, not uncertainty about a real-world mean or multiplicity-adjusted comparisons. All results depend on this fixed small set of models, sample sizes, bandwidths and percentile implementation. Positive serial dependence and skewness can coexist; neither method tested is guaranteed to achieve nominal coverage. No simulation settings were selected for favorable results.

References: Newey and West (1987), *A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix*, Econometrica 55(3), 703–708, [working paper](https://www.nber.org/papers/t0055); Politis and Romano, [A Circular Block-Resampling Procedure for Stationary Data](https://statistics.stanford.edu/technical-reports/circular-block-resampling-procedure-stationary-data), Stanford technical report (1991), published 1992 in *Exploring the Limits of Bootstrap*, pp. 263–270. This code implements illustrative fixed-bandwidth/fixed-length variants; it does not replicate the authors' entire development.

## Reproduction and checks

Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, Linux x86-64. No network-dependent inputs or external datasets; fixed NumPy PCG64 seed. From this directory:

```sh
python -m pip install -r requirements.txt
sha256sum -c FROZEN.sha256
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m unittest -v
python study.py --out fresh-results
python audit.py --out fresh-results
python figure.py fresh-results
diff -r results fresh-results
sha256sum -c ARTIFACTS.sha256
```

Seven unit tests passed, including independently constructed full covariance and Bartlett matrices, direct wrapped/truncated block samples and stationary initialization. Independent record audit verified all 132,000 interval records, 66 summaries and 54 paired differences, and re-generated the 132 individual intervals from the first and last replicate in each latent scenario by separate implementations. Maximum numerical discrepancy 1.78e-15. Both reference Linux runs produced byte-identical raw records, summaries, paired results, audit and SVG. An independent Apple M1 full replay passed all seven tests, with identical coverage decisions, paired results, audit and SVG; maximum difference in raw numeric cells 2.67e-15 and summary cells 4.45e-16 (roundoff). Prepared with automated development assistance; not a peer-reviewed publication. No new code license is assigned for the original synthetic simulation; no third-party source data or model outputs.
