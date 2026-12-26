# Exact finite-sample coverage of confidence intervals for a Bernoulli mean

This extension to [Confidence intervals for the mean under skewness](../README.md) switches from Monte Carlo samples of continuous distributions to the analytically enumerable Bernoulli mean. It is an educational reproduction of established statistical behavior, not a new technique or a novel result. No empirical or external data are used.

## Frozen design

See [PROTOCOL.md](PROTOCOL.md). With X successes in n independent Bernoulli trials, the arithmetic mean estimate is X/n. Five nominal 95% interval procedures are compared: Wald (normal approximation, clipped), Wilson (score inversion without continuity correction), Clopper–Pearson (equal binomial tails), equal-tailed Jeffreys beta posterior credible interval, and an endpoint-adjusted Jeffreys variant with lower limit zero at X=0 and upper limit one at X=n. This particular endpoint adjustment is only one possible modified Jeffreys procedure. For a fixed true p, coverage is the sum of the Binomial(n,p) masses over counts whose intervals contain p; expected length weights interval length by the same masses.

All probabilities use the 1,007-point rational grid defined in the protocol, including endpoints and extra rare probabilities; n=10,30,100,300. Coverage summation is exact integer arithmetic, with floating-point interval endpoints checked by alternative inversion. Length uses floating point. The region summaries give equal weight to the selected grid points, not a real-world distribution of p.

## Coverage at n=100

| True mean p | Wald | Wilson | Clopper–Pearson | Jeffreys | Endpoint-adjusted Jeffreys |
|---:|---:|---:|---:|---:|---:|
| 0 | 100.00% | 100.00% | 100.00% | 0.00% | 100.00% |
| 0.00001 | 0.10% | 99.90% | 99.90% | 99.90% | 99.90% |
| **0.001 (primary)** | **9.52%** | **90.48%** | **99.54%** | **90.48%** | **90.48%** |
| 0.01 | 63.34% | 92.06% | 98.16% | 98.16% | 98.16% |
| 0.5 | 94.31% | 94.31% | 96.48% | 94.31% | 94.31% |

At p=.001, zero successes occur with probability 90.48%. The Wald interval degenerates to [0,0] on zero successes, excluding a small positive true p. Its expected length at that p is only .00289 versus .03855 Wilson, .03799 Clopper–Pearson, .02671 endpoint-adjusted Jeffreys; this short length is not evidence of better inference. The same issue occurs near one by symmetry.

At p=.001 the Wilson and Jeffreys intervals cover when no successes occur, but still miss the nominal target. The Clopper–Pearson procedure covers additional count outcomes, producing more than nominal coverage at that parameter. Its behavior is discrete rather than exactly 95%. The raw Jeffreys posterior quantiles exclude exact zero and one, yielding zero frequentist coverage at those boundary parameter values; changing only the two endpoints fixes the exact boundaries without generally eliminating near-boundary undercoverage.

## Full fixed grid, n=100

| Method | Min coverage | Grid points below 95% | Mean coverage | Mean expected length |
|---|---:|---:|---:|---:|
| Wald | 0.10% | 887/1,007 | 91.79% | .15079 |
| Wilson | 90.48% | 445/1,007 | 95.13% | .15148 |
| Clopper–Pearson | 95.04% | 0/1,007 | 96.47% | .16057 |
| Jeffreys (raw) | 0.00% | 507/1,007 | 94.81% | .15084 |
| Jeffreys (endpoints) | 88.06% | 505/1,007 | 95.01% | .15084 |

A mean coverage near 95% does not imply pointwise nominal coverage. Across the four sample sizes, exact CP coverage remains at least 95% at all examined parameters (consistent with its known conservatism). For n=100, its mean expected length is higher than the other methods on this particular equal-weight grid. In the 26 rare interior points, the Wald mean coverage is only 31.20%, vs Wilson 95.35%, CP 99.02%, and endpoint-adjusted Jeffreys 96.78%. These are finite-grid descriptive comparisons; alternative grid density, prior weighting, other confidence levels, methods, or sampling dependence can change the averages and rankings.

## Verification and reproduction

- Six unit tests, including 108 direct combinatorial mass comparisons and selected-point inversion controls.
- 4,028 exact binomial distributions, 20,140 coverage/length records, 2,235,540 independently inverted membership checks. All exact mass sums conserve probability and all coverage counts are symmetric for complementary parameters. Independently aggregated SciPy PMF coverage agrees within 1.43e-14; length symmetry to 3.34e-16.
- No simulation, random seed, sampling error or paid services. Two deterministic runs yield byte-identical result CSVs and JSON.
- Pre-run test correction: the original frozen test incorrectly assumed raw Jeffreys coverage was zero at p=.00001,n=100. That value actually lies above the raw zero-count lower bound; the test was corrected to the exact parameter boundary p=0 before the full grid evaluation. The original manifest is preserved as FROZEN-before-test-correction.sha256. No protocol or analysis code changed.

Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0:
```sh
python -m pip install -r requirements.txt
sha256sum -c FROZEN.sha256
python -m unittest -v
python study.py /tmp/binomial-ci-replay
diff -r results /tmp/binomial-ci-replay
sha256sum -c ARTIFACTS.sha256
```

Full [coverage records](results/coverage.csv), [summary](results/summary.csv), [audit](results/audit.json).

References: Brown, Cai and DasGupta (2001), [Interval Estimation for a Binomial Proportion](https://doi.org/10.1214/ss/1009213286), Statistical Science 16(2), 101–133; [SciPy proportion_ci documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats._result_classes.BinomTestResult.proportion_ci.html); [NIST engineering statistics handbook: binomial proportion confidence intervals](https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm). The interval behavior is known and the fixed-grid results are independently reproduced here. Existing repository code license applies.
