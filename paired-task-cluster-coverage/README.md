# Paired benchmark uncertainty when repeated trials are missing

**An independent fixed-seed simulation of interval coverage and estimand choice.** Repeated agent/model trials on the same task share task-specific difficulty and specialization. Treating trials or attempts as independent may understate how much a comparison would change with a new set of tasks. Differential missing measurements can additionally change the population quantity being estimated, even if uncertainty is estimated well.

This educational extension builds on the original [mean confidence-interval simulation](https://github.com/iiankitsingh/mean-ci-under-skewness). Its motivation includes the public [OLMo-Eval #658 discussion](https://github.com/allenai/olmo-eval/pull/658#issuecomment-8089619536) of trial-weighted common-task estimates and paired clustering. This is an independent synthetic study, **not** an implementation or evaluation of that PR, actual Terminal-Bench performance, a project affiliation, or an accepted upstream contribution.

## Main results

The four-type population has true full equal-task mean A−B of **+0.50 percentage points** (A is slightly better by this definition). Model-by-task specialization induces between-task variation. Under random 3% measurement dropout, the matched measured-trial ratio has the same population target. Under differential, difficulty-dependent 3.5% mean dropout per model, the exact common-measured-trial ratio target changes to **−0.503 pp** even though the full equal-task target is unchanged. In the deliberately out-of-budget 18.5% stress scenario, this target becomes −7.024 pp. The matched equal-task population difference remains approximately +0.50 pp in all three cases. These are exact analytical finite-mixture targets, not noisy estimates.

| 89 tasks × 5 attempts, 1,500 replicates per scenario | Independent-trial Wald | Attempt-level Welch | Paired cluster t | Paired percentile bootstrap | Equal-task paired t* |
|---|---:|---:|---:|---:|---:|
| Random dropout | 84.73% | 81.47% | **95.27%** | 94.87% | 95.53% |
| Differential low dropout | 84.33% | 81.07% | **95.00%** | 93.93% | 94.67% |
| Differential stress dropout | 87.33% | 85.40% | **95.20%** | 94.67% | 95.80% |

*Each method is evaluated against its own exact matched population estimand; equal-task t targets a different quantity under differential dropout. All 45,000 intervals were defined in the fixed simulation. Primary paired coverage gains for clustered t vs independent-trial Wald at n=89: random +10.53 pp (pointwise Monte Carlo interval [8.98,12.09]); differential low +10.67 pp ([9.10,12.23]). These reflect paired simulation uncertainty only. The clustered intervals were wider, appropriately reflecting task-level variation. With 20 tasks, percentile bootstrap coverage was 92.80%, 92.67%, and 93.27% respectively; clustered t was 95.20%, 94.47%, and 95.00% in these scenarios, not a universal guarantee.

![Synthetic coverage and estimand mismatch](results/coverage.svg)

The stress case illustrates why uncertainty correction alone cannot fix the wrong estimand: at n=89, cluster t covered the correct matched measured-trial ratio 95.20% of the time but the full-task population difference only 67.40%. Its point estimate had the opposite sign from the full population difference in 92.87% of replicates. The equal-task method covered its own matched equal-task target and the full difference in 95.80% of replicates, because those two targets are nearly equal in this particular synthetic mechanism. This does not imply equal-task weighting always resolves missingness.

A conditional sensitivity restricting both realized harness error rates to ≤5% retained 1,473/1,500 random and 1,363/1,500 low-differential n=89 datasets; calibrated cluster-t coverage of their original scenario-specific ratio targets was 95.18% and 95.38%. No stress draws met that budget; stress results are illustrative, not compliant production-run results. Conditional selection itself may change the population target; the sensitivity is not a coverage guarantee on conditioned runs.

## Design and reproducibility

Three independently specified dropout mechanisms, n=20 and n=89 tasks, five attempts per model, and 1,500 datasets per scenario give 9,000 synthetic datasets and 45,000 interval records. Each paired percentile bootstrap uses 399 independently seeded resamples of the matched task IDs. The matched subset requires at least one measured trial for both models. Harness dropout is independent of potential outcome conditional on task type; probability varies by type and model. Task type and both measured/winning bits are retained in `results/raw_trials.npz` (safe plain numeric arrays). The finite-mixture targets are computed as exact rational numbers in `results/targets.json`. For the ratio estimate and interval construction, every measured denominator is recalculated on the **same common-measured-task set**. The analytic cluster variance is the paired ratio delta-method approximation, not asserted to be exactly the finite-sample nonlinear bootstrap variance. The two unpaired baselines are deliberately inadequate variance controls with the same ratio point estimate; they are not general statistical recommendations. Monte Carlo coverage is count/1,500; all undefined cases are counted as noncoverage, but none occurred. No multiple-comparison correction or real-world inferential conclusion is claimed.

The [protocol](PROTOCOL.md) and implementation/test hashes were frozen before running the simulation. The numerical environment is Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, CPU only, with no public/paid API, no actual model inference and no external corpus. Run:

```bash
python -m pip install -r requirements.txt
sha256sum -c FROZEN.sha256
python -m unittest -v
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python study.py --out replay
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 python audit.py --out replay
python figure.py replay/summary.csv
```

`results/intervals.csv.gz` is a deterministic gzip of all 45,000 interval records; `gzip -dc results/intervals.csv.gz > intervals.csv` restores the exact raw CSV. The direct simulator and independent audit use separate calculations; the auditor enumerates the finite binomial measurement-count pairs for the exact theoretical targets, reconstructs every observed sample and bootstrap draw from fixed seeds, computes the analytic ratio SE via a covariance decomposition, and verifies all reported intervals and summaries. Two complete runs reproduced every stored result byte-for-byte. Data-derived figure and full audit logs are included. See `VALIDATION.txt` and `ARTIFACTS.sha256`.

Limitations: simulated independent tasks drawn from a four-stratum mixture, conditional independent successes/dropout, fixed replicate and bootstrap counts, no actual observed benchmarks, no model fitting, no general guarantee for informative missingness or more complex dependency. Results are an educational reproducibility study; they neither assign credit for a project nor claim peer review. Existing repository scope is preserved, no new license grant. Prepared with automated development assistance.
