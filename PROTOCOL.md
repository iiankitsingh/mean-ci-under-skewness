# Pre-specified local Monte Carlo protocol

Research question: How do classical two-sided Student-t confidence intervals and nonparametric percentile-bootstrap intervals for a population mean behave in a normal model and a right-skewed lognormal model, at n=10,30,100?

- Populations: standard normal N(0,1), true mean 0; lognormal exp(N(0,1)), true mean exp(1/2). Independent identically distributed observations.
- Nominal confidence level: 95%. The t interval uses sample standard deviation with ddof=1 and t(n-1) quantiles. The percentile interval uses 999 size-n resamples with replacement, and the 2.5% and 97.5% sample-mean quantiles (NumPy linear interpolation). No parametric bootstrap or bootstrap-t.
- Every population × sample-size scenario has 2,000 Monte Carlo replicates; both methods use the same observed sample. The master seed is 20261226, via NumPy SeedSequence([master_seed, distribution_id, n]) with independent sample and resample PCG64 streams. IDs: normal=1, lognormal=2. Seed, methods and scenarios are set before execution; no selective reruns or post-hoc tuning.
- Outcome: coverage of the exact true mean, empirical coverage proportion, binomial Monte Carlo standard error sqrt(p(1-p)/R), coverage ±1.96 MCSE clipped to [0,1] (approximate simulation uncertainty, not a confidence interval for the underlying population mean), mean and median interval length. Paired bootstrap-minus-t coverage difference and its empirical paired MCSE.
- Resampling is batched in groups of 20 replicates for low memory. No model calls, no data downloads, no inferential claims beyond the stated data-generating processes.
