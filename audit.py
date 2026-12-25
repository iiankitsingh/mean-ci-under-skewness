"""Independently check raw output integrity and summary calculations."""
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).parent / "results"


def read_csv(name):
    with (ROOT / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def close(actual, expected):
    assert math.isclose(float(actual), float(expected), rel_tol=1e-12, abs_tol=1e-12)


def main():
    raw = read_csv("replicate_intervals.csv")
    summary = read_csv("summary.csv")
    paired = read_csv("paired_differences.csv")
    groups, hits = defaultdict(list), {}
    for row in raw:
        key = (row["population"], row["n"], row["method"], int(row["replicate"]))
        assert key not in hits
        lower, upper, truth = map(float, (row["lower"], row["upper"], row["true_mean"]))
        assert math.isfinite(lower) and math.isfinite(upper) and lower <= upper
        assert int(row["covered"]) == int(lower <= truth <= upper)
        close(row["length"], upper - lower)
        hits[key] = int(row["covered"])
        groups[key[:3]].append(row)
    assert len(raw) == 24000 and len(groups) == 12 and len(summary) == 12 and len(paired) == 6
    for row in summary:
        key = (row["population"], row["n"], row["method"])
        records = groups[key]
        assert len(records) == int(row["repetitions"]) == 2000
        assert sorted(int(r["replicate"]) for r in records) == list(range(1, 2001))
        count = sum(int(r["covered"]) for r in records)
        assert count == int(row["covered"])
        coverage = count / len(records)
        se = math.sqrt(coverage * (1 - coverage) / len(records))
        close(row["coverage"], coverage)
        close(row["coverage_mcse"], se)
        close(row["mc95_lower"], max(0, coverage - 1.96 * se))
        close(row["mc95_upper"], min(1, coverage + 1.96 * se))
        lengths = [float(r["length"]) for r in records]
        close(row["mean_length"], statistics.fmean(lengths))
        close(row["median_length"], statistics.median(lengths))
    for row in paired:
        p, n = row["population"], row["n"]
        d = [hits[p, n, "percentile_bootstrap", i] - hits[p, n, "student_t", i]
             for i in range(1, 2001)]
        delta = statistics.fmean(d)
        se = statistics.stdev(d) / math.sqrt(len(d))
        close(row["bootstrap_minus_t_coverage"], delta)
        close(row["paired_mcse"], se)
        close(row["mc95_lower"], max(-1, delta - 1.96 * se))
        close(row["mc95_upper"], min(1, delta + 1.96 * se))
    print("Audit passed: 24,000 unique intervals, all coverage/lengths, 12 summaries and 6 paired differences.")


if __name__ == "__main__":
    main()
