"""Create an offline, dependency-free SVG coverage figure from summary.csv."""
import csv
from pathlib import Path

ROOT = Path(__file__).parent
with (ROOT / "results/summary.csv").open(encoding="utf-8") as handle:
    rows = list(csv.DictReader(handle))

width, height = 1000, 520
colors = {"student_t": "#0072B5", "percentile_bootstrap": "#B65322"}
titles = {"normal": "Standard normal", "lognormal": "Lognormal (log SD = 1)"}
svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
       '<rect width="100%" height="100%" fill="white"/>',
       '<style>text{font-family:Arial,sans-serif;fill:#172b3a}.title{font-size:25px;font-weight:700}.subtitle{font-size:14px}.panel{font-size:18px;font-weight:700}.tick{font-size:13px}.note{font-size:12px;fill:#52616d}</style>',
       '<text x="55" y="40" class="title">Coverage of 95% mean confidence intervals</text>',
       '<text x="55" y="65" class="subtitle">2,000 Monte Carlo samples per scenario; percentile bootstrap with 999 resamples</text>']
top, bottom = 125, 405
minimum, maximum = 0.77, 0.98

def y(value):
    return bottom - (value - minimum) / (maximum - minimum) * (bottom - top)

for pop, left in [("normal", 80), ("lognormal", 560)]:
    right = left + 360
    svg.append(f'<text x="{(left+right)/2}" y="105" text-anchor="middle" class="panel">{titles[pop]}</text>')
    for tick in [.80, .85, .90, .95]:
        yt = y(tick)
        svg.append(f'<line x1="{left}" y1="{yt:.2f}" x2="{right}" y2="{yt:.2f}" stroke="#d8e0e5"/>')
        svg.append(f'<text x="{left-12}" y="{yt+4:.2f}" text-anchor="end" class="tick">{tick:.0%}</text>')
    yt = y(.95)
    svg.append(f'<line x1="{left}" y1="{yt:.2f}" x2="{right}" y2="{yt:.2f}" stroke="#455561" stroke-dasharray="6 4" stroke-width="1.5"/>')
    svg.append(f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#81939f"/>')
    positions = {10: left+45, 30: left+180, 100: left+315}
    for n, xp in positions.items():
        svg.append(f'<text x="{xp}" y="{bottom+24}" text-anchor="middle" class="tick">{n}</text>')
    svg.append(f'<text x="{(left+right)/2}" y="{bottom+47}" text-anchor="middle" class="tick">Sample size n</text>')
    for method, offset in [("student_t", -8), ("percentile_bootstrap", 8)]:
        data = [r for r in rows if r["population"] == pop and r["method"] == method]
        color = colors[method]
        pts = [(positions[int(r["n"])]+offset, y(float(r["coverage"]))) for r in data]
        svg.append(f'<polyline points="{" ".join(f"{x:.2f},{v:.2f}" for x,v in pts)}" fill="none" stroke="{color}" stroke-width="2"/>')
        for row, (xp, yp) in zip(data, pts):
            lo, hi = y(float(row["mc95_lower"])), y(float(row["mc95_upper"]))
            svg.append(f'<path d="M {xp} {hi:.2f} V {lo:.2f} M {xp-5} {hi:.2f} H {xp+5} M {xp-5} {lo:.2f} H {xp+5}" fill="none" stroke="{color}" stroke-width="1.5"/>')
            svg.append(f'<circle cx="{xp}" cy="{yp:.2f}" r="4.5" fill="{color}" stroke="white"/>')
for x, method, label in [(90, "student_t", "Student-t"), (270, "percentile_bootstrap", "Percentile bootstrap")]:
    svg.append(f'<line x1="{x}" y1="476" x2="{x+22}" y2="476" stroke="{colors[method]}" stroke-width="3"/>')
    svg.append(f'<circle cx="{x+11}" cy="476" r="4" fill="{colors[method]}"/>')
    svg.append(f'<text x="{x+30}" y="481" class="tick">{label}</text>')
svg.append('<line x1="500" y1="476" x2="530" y2="476" stroke="#455561" stroke-dasharray="6 4" stroke-width="1.5"/>')
svg.append('<text x="540" y="481" class="tick">Nominal 95%</text>')
svg.append('<text x="80" y="507" class="note">Whiskers: empirical coverage ± 1.96 Monte Carlo SE, pointwise and approximate. Vertical scale starts at 77%.</text>')
svg.append('</svg>')
(ROOT / "results/coverage.svg").write_text("\n".join(svg)+"\n", encoding="utf-8")
