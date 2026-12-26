# Finite-population mean intervals under unequal-probability observation
Prepared for Ankit Singh with automated development assistance. This extension to mean-ci-under-skewness is a separate design-based method-validation experiment, not an IID population bootstrap, survey analysis, or real-world missing-data study. All 480 fixed units and values are fictional. The full finite-population arithmetic mean is exactly 111/32 = 3.46875; outcomes range from 0 to 10. Two known strata contain 240 units each.

## Observation designs and estimators
Independent Bernoulli inclusion of each unit (implemented by equivalent binomial counts for eight fixed stratum/outcome groups). Four predeclared designs: equal inclusion p=0.5; unequal by stratum only (0.75/0.25); unequal by outcome within strata (0.75/0.5/0.25); and rare high outcomes (0.05 for value 10, otherwise 0.5). Ten thousand independent replicate count vectors per design, 40,000 total; seven interval constructions on the same observed samples. All 40,000 replicates have valid estimates for all methods.

Methods: observed complete-case normal interval with finite-population correction; known-stratum weighted means with conditional FPC; Horvitz–Thompson (HT) weighted mean with estimated design variance, or oracle known variance; HT Chebyshev known-variance control; Hájek ratio with normal linearization; deterministic identification bounds using known finite support [0,10]. HT/Hájek use **oracle inclusion probabilities**; when probability depends on an unseen outcome they may not be known in reality. This benchmark does not show how to recover them or resolve unknown outcome-dependent selection. No interval clipping. All endpoints inclusive.

## Results: coverage of the known finite mean

| Method | Equal p | Stratum-only | Outcome-dependent | Rare high |
|---|---:|---:|---:|---:|
| Complete-case normal FPC | 94.73% | 0.00% | 0.00% | 0.79% |
| Stratum-weighted normal FPC | 94.90% | 94.73% | 0.00% | 0.01% |
| HT normal estimated design variance | 94.94% | 94.70% | 94.46% | 89.32% |
| HT normal oracle known variance | 95.03% | 95.22% | 94.82% | 96.00% |
| HT Chebyshev oracle variance | 99.99% | 100.00% | 100.00% | 99.99% |
| Hájek normal linearization | 94.65% | 94.82% | 94.70% | 89.10% |
| Deterministic known-support bounds | 100.00% | 100.00% | 100.00% | 100.00% |

Each empirical percentage is from 10,000 independent replicates per design (pointwise Monte Carlo SE supplied in summary.csv). At 0% empirical coverage, there were no observed covering samples; not a proof that true coverage is zero. The known-stratum adjustment addresses the deliberately chosen stratum-only design but does not resolve unequal selection **within** strata in these examples. Its average point bias under the outcome-dependent design is −0.774 units, versus −1.209 for the complete-case mean. HT mean is design-unbiased when its inclusion probabilities are genuinely known; ratio Hájek is not exactly unbiased. In the rare-high case, HT and Hájek still undercover with estimated-variance normal intervals despite oracle inclusion probabilities; oracle known variance is a different benchmark, not an accessible general solution.

The deterministic identification bounds contain the finite-population mean by construction when all missing values lie in [0,10], irrespective of selection. Their average widths are 5.004, 5.001, 4.606 and 5.425 units; widths and interpretation are not comparable to a nominal-95% stochastic confidence interval as if both were the same procedure. HT Chebyshev additionally uses oracle variance and is theoretically conservative; its empirical near-100% coverage reflects these fixed distributions, not exact calibration. All methods' widths, biases, RMSEs and MCSEs are in summary.csv.

## Finite-sample design oracle
The exact rational design expectation of HT is 111/32 in every design. Exact variances: 241/5120, 5459/46080, 1907/15360, 2041/5120 respectively. Independently construct the full finite-sample distribution on the rational HT lattice through binomial probability convolution (floating evaluation of probabilities). Total mass, expectation and variance match analytic rational moments. Known-normal oracle distribution coverages are 94.99757%, 95.03805%, 95.01808%, 95.86793%; compare their Monte Carlo values above. The independently FFT-convolved binomial-polynomial audit reproduces those probabilities. The Chebyshev endpoints are evaluated with an exact squared-distance inequality on the rational lattice; it has at least nominal coverage by the variance inequality, and observed exact-distribution probabilities exceed 99.98% in these designs.

These are conditional on one fixed fictional population, explicit independent inclusion designs, known support and known oracle probabilities. Not a statement about real nonresponse, unknown probability selection, correlated observations, survey design, healthcare or policy. No novelty, universal superiority, causal, external validity or statistical significance claim. The primary lesson is to state observation and uncertainty assumptions instead of taking nominal intervals as robust to selection.

## Reproducibility
Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0. No external data, services, credentials or paid compute. Protocol frozen before simulation SHA256 656636da158383e1282d11a67644c0d5d6c41c444da7199f9997369f2d6603fc.
```
python -m unittest -v
python study.py
python audit.py
sha256sum -c replay.sha256
```
Seven tests passed; the reference environment exactly replayed three outputs. Independent Apple M1 replay passed all seven tests and the full analytic audit; sampled counts matched byte-for-byte and summary/analytic numeric cells differed only by at most 8.89e-16 (roundoff, no change in coverage counts). The independent standard-library Fraction deviation/moment audit reconstructs all 280,000 intervals from saved category counts and confirms all 28 aggregate records. Four independent binomial FFT polynomial convolutions (not simulation) confirm the analytic HT moment and finite-distribution coverage checks. counts.csv has 40,000 grouped count samples; summary.csv includes coverage/counts, widths, bias/RMSE, MCSE; analytic.csv exact rational design moments and lattice probability diagnostics. Results are descriptive simulation and finite mathematical checks only. No new dataset license or paper-publication/affiliation claim.
