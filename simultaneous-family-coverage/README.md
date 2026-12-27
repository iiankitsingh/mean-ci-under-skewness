# Simultaneous coverage of correlated normal sample-mean intervals

A fixed synthetic follow-up to the parent [confidence interval study](../README.md). Individual 95% confidence intervals are not automatically a 95% simultaneous confidence statement across a family of outcomes. This study compares known marginal Student-t, Bonferroni-adjusted Student-t, and Šidák-adjusted Student-t intervals in a small controlled Gaussian experiment. It is educational, not a new statistical method or evidence about real clinical, financial or other applied decisions.

## Fixed design

The [protocol](PROTOCOL.md) was locked before computing outcomes. For each of nine scenarios, 20,000 independently generated datasets contain 30 independent observations of a 2-, 5-, or 10-outcome normal vector, with all means zero, unit marginal variances, and within-observation equicorrelation 0, .5 or .9. All three methods use the same datasets, so family-coverage differences are paired. Each individual interval uses the ordinary sample standard deviation and the t distribution with 29 degrees of freedom. The marginal error rates are .05, .05/m and 1−.95^(1/m), respectively. Family success means **all** intervals contain their respective population means. Marginal coverage is the observed fraction of individual intervals covering; it is not the same estimand as family coverage.

## Results

Empirical simultaneous family coverage (%). Every scenario is shown; each cell is based on 20,000 matched simulated datasets.

| Outcomes | Correlation | Ordinary | Bonferroni | Šidák |
|---:|---:|---:|---:|---:|
| 2 | 0 | 90.155 | 95.145 | 95.085 |
| 2 | .5 | 90.810 | 95.300 | 95.230 |
| 2 | .9 | 93.050 | 96.180 | 96.105 |
| 5 | 0 | 77.295 | 95.195 | 95.130 |
| 5 | .5 | 81.300 | 95.645 | 95.565 |
| 5 | .9 | 89.455 | 97.395 | 97.360 |
| 10 | 0 | 59.710 | 95.030 | 94.930 |
| 10 | .5 | 70.670 | 96.125 | 96.005 |
| 10 | .9 | 87.240 | 98.405 | 98.355 |

At ten independent outcomes, the ordinary method still covered 94.961% of individual intervals, but only 59.710% of families. Under independence the exact product of marginal coverages is .95^10≈.598737; the observed family proportion is within one theoretical Monte Carlo standard error. Across all nine independent-product controls (three methods × three family sizes at rho=0), the largest absolute discrepancy was less than .85 theoretical Monte Carlo standard errors. Šidák equals nominal 95% family coverage under independence; Bonferroni's product here is slightly above 95%. Observed values may be slightly above or below a theoretical reference due to simulation uncertainty.

At high positive correlation in this particular design, misses can cluster across outcomes, so ordinary family coverage is higher but remains below 95% for the tested scenarios. Both adjusted methods are more conservative in these highly correlated scenarios. The width tradeoff is visible: at ten independent outcomes, mean individual width was .7403 ordinary, 1.0997 Bonferroni and 1.0964 Šidák (roughly 48% wider for either adjustment). The intervals are nested on every generated dataset: the stricter Bonferroni cutoff is always at least as large as Šidák's, which is at least as large as ordinary; higher family coverage is not free precision.

[Complete summary](results/summary.csv) includes coverage counts, nominal and observed marginal coverage, approximate pointwise Monte Carlo ranges and widths. [Paired contrasts](results/paired.csv) report all three contrasts in every scenario, with gains, losses, ties and paired Monte Carlo precision. With ten independent outcomes, Bonferroni improves family coverage over ordinary by 35.320 percentage points; Šidák by 35.220 points. These are matched Monte Carlo contrasts, not claims of universal optimality or improved inference in real applications. The small Bonferroni–Šidák difference is expected from the nested widths, not a general preference between methods.

## Reproduce and scope

From this folder with the parent's pinned NumPy 2.5.5 and SciPy 1.18.1 (Python 3.12):

```sh
python -m unittest -v
python study.py --out fresh-results
python audit.py --out fresh-results
diff -qr results fresh-results
```

Two full Linux CPython 3.12.16 runs produced byte-identical aggregate CSVs. Five tests passed. A separate independent implementation reclassified every 540,000 family-method and 3,060,000 individual-method indicator using uncentered sufficient sums and CDF-bisected t criticals; it recomputed 594 aggregate fields (including paired uncertainty) and verified nine theoretical independence controls. It checks counts exactly and numerical aggregate values within 2e-10 absolute/relative tolerance. Run without Python `-O` because the independent audit uses assertions. Two additional complete Apple M1 replays (Python 3.12.15, the same NumPy/SciPy pins) matched one another and both published Linux CSVs byte-for-byte; see [Mac replay](MAC-REPLAY.md). Platform numeric differences may occur outside these tested environments. See `PROTOCOL.sha256` and `SHA256SUMS`. Only aggregate result files are retained. All 180,000 datasets are synthetic and generated from fixed seed streams; no external data, model inference or new license grant.

Bonferroni follows the union bound with exact marginal t coverage, without requiring independent outcomes. The Šidák independence-product identity is not asserted for arbitrary dependence; correlated results are empirical for the fixed positive-equicorrelation normal design. This study does not examine other sample sizes, negative/heterogeneous correlation, nonnormality, selected families, unequal sample sizes, missing data, or multiplicity-adjusted comparisons over scenarios. The reported approximate confidence ranges quantify independent-dataset simulation error only, not real-world uncertainty. Prepared with automated statistical coding assistance; not peer reviewed.
