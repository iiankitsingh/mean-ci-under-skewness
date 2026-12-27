"""Read-only completeness audit of the original fixed Monte Carlo report."""
import argparse
import csv
import json
import math
from pathlib import Path

import audit

RESULTS = Path(__file__).resolve().parent / "results"
POPULATIONS = {"normal": 0.0, "lognormal": math.exp(0.5)}
SIZES = ("10", "30", "100")
METHODS = ("student_t", "percentile_bootstrap")
REPETITIONS = 2000
GROUPS = {(p, n, m) for p in POPULATIONS for n in SIZES for m in METHODS}
PAIRS = {(p, n) for p in POPULATIONS for n in SIZES}
RAW_KEYS = {(*g, str(i)) for g in GROUPS for i in range(1, REPETITIONS + 1)}
HEADERS = {
    "replicate_intervals.csv": "population,n,replicate,method,true_mean,lower,upper,covered,length",
    "summary.csv": "population,n,method,true_mean,repetitions,covered,coverage,coverage_mcse,mc95_lower,mc95_upper,mean_length,median_length",
    "paired_differences.csv": "population,n,repetitions,bootstrap_minus_t_coverage,paired_mcse,mc95_lower,mc95_upper",
}
METADATA = {
    "master_seed": 20261226,
    "generator": "numpy.random.Generator(PCG64)",
    "seed_scheme": "SeedSequence([master_seed, population_id, n]).spawn(2)",
    "population_ids": {"normal": 1, "lognormal": 2},
    "sample_sizes": [10, 30, 100],
    "repetitions": REPETITIONS,
    "bootstrap_resamples": 999,
    "bootstrap_batch": 20,
    "nominal_coverage": 0.95,
    "quantile_method": "linear",
    "results_rows": len(RAW_KEYS),
    "numpy": "2.5.5",
    "scipy": "1.18.1",
}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


def same_truth(value, expected):
    # Exact zero for normal; one ULP accommodates platform exp(1/2) rounding.
    actual = float(value)
    return math.isfinite(actual) and (
        actual == expected if expected == 0 else abs(actual - expected) <= math.ulp(expected)
    )


def read_rows(root, name):
    with (root / name).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        require(reader.fieldnames == HEADERS[name].split(","), f"Unexpected header: {name}")
        rows = list(reader)
    require(all(None not in r and None not in r.values() for r in rows), f"Incomplete row: {name}")
    return rows


def exact_keys(rows, fields, expected, name):
    keys = [tuple(row[f] for f in fields) for row in rows]
    require(len(keys) == len(set(keys)), f"Duplicate protocol key: {name}")
    require(set(keys) == expected, f"Missing or unexpected protocol keys: {name}")


def same_value(actual, expected):
    # Equality alone permits bools in integer fields; keep exact JSON types.
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(same_value(actual[k], v) for k, v in expected.items())
    if isinstance(expected, list):
        return len(actual) == len(expected) and all(same_value(a, e) for a, e in zip(actual, expected))
    return actual == expected


def audit_report(root=RESULTS):
    root = Path(root)
    require(__debug__, "Run without Python -O: the historical numerical audit uses assertions.")
    raw = read_rows(root, "replicate_intervals.csv")
    summary = read_rows(root, "summary.csv")
    paired = read_rows(root, "paired_differences.csv")
    exact_keys(raw, ("population", "n", "method", "replicate"), RAW_KEYS, "raw intervals")
    exact_keys(summary, ("population", "n", "method"), GROUPS, "summary")
    exact_keys(paired, ("population", "n"), PAIRS, "paired differences")

    for row in raw:
        truth = POPULATIONS[row["population"]]
        require(same_truth(row["true_mean"], truth), "Raw true_mean disagrees with protocol")
        lower, upper = float(row["lower"]), float(row["upper"])
        require(math.isfinite(lower) and math.isfinite(upper) and lower <= upper, "Invalid interval endpoints")
        require(row["covered"] in ("0", "1") and int(row["covered"]) == int(lower <= truth <= upper),
                "Coverage disagrees with protocol true mean")
    for row in summary:
        require(same_truth(row["true_mean"], POPULATIONS[row["population"]]), "Summary true_mean disagrees with protocol")
        require(row["repetitions"] == str(REPETITIONS), "Summary repetitions disagree with protocol")
    for row in paired:
        require(row["repetitions"] == str(REPETITIONS), "Paired repetitions disagree with protocol")

    metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
    require(isinstance(metadata, dict), "Metadata must be an object")
    for key, expected in METADATA.items():
        require(key in metadata and same_value(metadata[key], expected), f"Metadata {key} disagrees with protocol")
    truths = metadata.get("true_means")
    require(isinstance(truths, dict) and truths.keys() == POPULATIONS.keys(), "Metadata true_mean population keys disagree with protocol")
    for key, truth in POPULATIONS.items():
        require(type(truths[key]) is float and same_truth(truths[key], truth), "Metadata true_mean disagrees with protocol")
    for key in ("python", "platform", "machine"):
        require(isinstance(metadata.get(key), str) and bool(metadata[key].strip()), f"Missing metadata {key}")

    # Keep the original independent coverage, lengths, uncertainty and paired
    # arithmetic checks exactly as published. The optional path is read-only.
    previous = audit.ROOT
    try:
        audit.ROOT = root
        audit.main()
    finally:
        audit.ROOT = previous
    print("Strict protocol audit passed: all 24,000 exact interval keys, 12 summary groups, 6 paired groups, known true means and fixed metadata.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS,
                        help="Existing directory containing the original-format fixed-protocol result tables")
    args = parser.parse_args()
    try:
        audit_report(args.results)
    except (AssertionError, ValueError, KeyError, OSError, TypeError) as exc:
        parser.exit(1, f"Strict audit failed: {exc or 'original numerical audit assertion'}\n")


if __name__ == "__main__":
    main()
