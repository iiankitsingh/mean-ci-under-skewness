"""Metadata-free evidence SVG derived only from recorded summary and targets."""
import csv,json,sys
from pathlib import Path
from fractions import Fraction
p=Path(sys.argv[1]);r=list(csv.DictReader(p.open()));targets=json.loads(p.with_name('targets.json').read_text());scenarios=['random','differential_low','differential_stress'];names=['Random 3%','Differential 3.5%','Stress 18.5%'];methods=['trial_wald','attempt_welch','cluster_t','paired_bootstrap','equal_task_t'];cols=['#a9b2bc','#7b92ae','#0b9e85','#2977b1','#e8a545'];labels=['Independent trial','Attempt Welch','Paired cluster t','Paired bootstrap','Equal-task t']
svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 560" role="img" aria-labelledby="ttl desc"><title id="ttl">Paired benchmark coverage and target mismatch</title><desc id="desc">Nominal 95 percent intervals for 89 tasks, each five trials; exact population estimands for three synthetic measurement models.</desc><rect width="1120" height="560" fill="white"/><g font-family="Arial,sans-serif" fill="#172b3b">','<text x="30" y="43" font-size="26" font-weight="bold">Clustering fixes coverage; it cannot fix the estimand</text>','<text x="30" y="73" font-size="15">89 tasks × 5 trials · 1,500 synthetic datasets per scenario · 95% nominal</text>','<text x="35" y="112" font-size="18" font-weight="bold">Coverage of each method’s actual target</text>','<text x="675" y="112" font-size="18" font-weight="bold">Exact population difference A−B (pp)</text>']
for v in range(70,101,5):
 y=400-(v-70)*8;svg.append(f'<path d="M55 {y} H620" stroke="#e0e6eb"/><text x="49" y="{y+4}" font-size="11" text-anchor="end">{v}%</text>')
svg.append('<path d="M55 200 H620" stroke="#cf7e2a" stroke-dasharray="5 3" stroke-width="1.5"/>')
for i,s in enumerate(scenarios):
 x0=85+i*188
 for j,(m,col) in enumerate(zip(methods,cols)):
  row=next(x for x in r if x['scenario']==s and x['method']==m and x['n']=='89' and x['subset']=='all');v=100*float(row['coverage_target']);y=400-(v-70)*8;x=x0+j*29;svg.append(f'<rect x="{x}" y="{y:.2f}" width="24" height="{400-y:.2f}" fill="{col}"/><text x="{x+12}" y="{y-4:.2f}" font-size="10" text-anchor="middle">{v:.1f}</text>')
 svg.append(f'<text x="{x0+69}" y="424" font-size="12" text-anchor="middle">{names[i]}</text>')
for i,(m,l,col) in enumerate(zip(methods,labels,cols)):
 x=55+(i%3)*183;y=450+(i//3)*24;svg.append(f'<rect x="{x}" y="{y}" width="14" height="12" fill="{col}"/><text x="{x+20}" y="{y+11}" font-size="12">{l}</text>')
zero=940;scale=31;svg.append(f'<line x1="{zero}" y1="137" x2="{zero}" y2="412" stroke="#637487"/>')
for i,s in enumerate(scenarios):
 y=163+i*88;svg.append(f'<text x="675" y="{y}" font-size="13">{names[i]}</text>')
 for j,(key,col) in enumerate([('ratio','#2977b1'),('full','#e8a545')]):
  v=100*float(Fraction(targets[s][key]));x=zero+v*scale;yy=y+9+j*25;svg.append(f'<rect x="{min(x,zero):.3f}" y="{yy}" width="{abs(x-zero):.3f}" height="15" fill="{col}"/><text x="{x-4 if v<0 else x+5:.3f}" y="{yy+12}" text-anchor="{"end" if v<0 else "start"}" font-size="11">{v:+.2f}</text>')
svg.append('<rect x="678" y="435" width="14" height="12" fill="#2977b1"/><text x="698" y="446" font-size="12">Common measured-trial ratio</text><rect x="678" y="460" width="14" height="12" fill="#e8a545"/><text x="698" y="471" font-size="12">Full equal-task difference</text>')
svg.append('<text x="30" y="530" font-size="13" fill="#526479">Synthetic simulation only. Equal-task t uses a different target under differential dropout. Stress intentionally exceeds a typical failure budget.</text></g></svg>');p.with_name('coverage.svg').write_text('\n'.join(svg)+'\n')
