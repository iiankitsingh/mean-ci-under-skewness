"""Deterministic SVG from summary, no external dependencies."""
import csv,sys
from pathlib import Path

def make(out):
    rs=list(csv.DictReader((out/"summary.csv").open()))
    colors={"iid_t":"#C44E52","hac_L7":"#4C72B0","hac_L14":"#227D45","cbb_L7":"#8172B3","cbb_L14":"#CC8A20","known_cov_gaussian":"#444444"}
    labels={"iid_t":"IID t","hac_L7":"HAC 7","hac_L14":"HAC 14","cbb_L7":"CBB 7","cbb_L14":"CBB 14","known_cov_gaussian":"Known covariance"}
    svg=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 485" font-family="sans-serif">','<rect width="900" height="485" fill="white"/>','<text x="450" y="32" text-anchor="middle" font-size="20" font-weight="bold">95% mean interval coverage under stationary dependence</text>','<text x="450" y="53" text-anchor="middle" font-size="13">n=240; 2,000 paired series per scenario; known Gaussian covariance is an infeasible oracle</text>']
    for k,kind in enumerate(("gaussian","lognormal")):
        left=65+440*k; top=88; width=350; ht=280
        def xx(v):return left+width*v/.9
        def yy(v):return top+ht*(1-v)
        svg.append(f'<text x="{left+width/2}" y="77" text-anchor="middle" font-weight="bold">{kind.title()}</text>')
        for v in (0,.25,.5,.75,.95,1):
            y=yy(v);dash=' stroke-dasharray="4 4"' if v==.95 else ''
            svg+= [f'<line x1="{left}" x2="{left+width}" y1="{y}" y2="{y}" stroke="#ddd"{dash}/>',f'<text x="{left-8}" y="{y+4}" font-size="11" text-anchor="end">{v:.0%}</text>']
        for x in (0,.5,.9):
            svg.append(f'<text x="{xx(x)}" y="{top+ht+17}" text-anchor="middle" font-size="12">{x:g}</text>')
        svg.append(f'<text x="{left+width/2}" y="{top+ht+35}" text-anchor="middle" font-size="12">Latent AR(1) phi</text>')
        for m,c in colors.items():
            points=sorted((float(r["phi"]),float(r["coverage"])) for r in rs if r["distribution"]==kind and r["n"]=="240" and r["method"]==m)
            if not points:continue
            p=" ".join(f"{xx(x):.3f},{yy(y):.3f}" for x,y in points)
            svg.append(f'<polyline points="{p}" stroke="{c}" stroke-width="2.5" fill="none"/>')
            for x,y in points: svg.append(f'<circle cx="{xx(x):.3f}" cy="{yy(y):.3f}" r="4" fill="{c}"/>')
    for i,(m,c) in enumerate(colors.items()):
        x=43+(i%3)*290;y=430+(i//3)*24
        svg.extend([f'<line x1="{x}" x2="{x+32}" y1="{y}" y2="{y}" stroke="{c}" stroke-width="3"/>',f'<text x="{x+38}" y="{y+4}" font-size="12">{labels[m]}</text>'])
    svg.append("</svg>")
    (out/"coverage.svg").write_text("\n".join(svg)+"\n")

if __name__=="__main__":make(Path(sys.argv[1] if len(sys.argv)>1 else "results"))
