# Gap-to-HGS version of the boundary test on the labelled subset (run after label_boundary.py):
#   python analyze_boundary_gap.py
# Uses the first N labelled instances of result/boundary/test_{dataset}_C{C}_{capacity,blend*}.npz.
# gap = 100*(student - hgs)/hgs per instance; diff = gap(capacity) - gap(blend), positive = blending is better.
import csv, glob, os, re, sys
import numpy as np
try:
    from scipy.stats import wilcoxon
except Exception:
    wilcoxon = None

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'result', 'boundary')
rng = np.random.default_rng(0)
rows = []
print(f"{'dataset':<11}{'C':>5}{'n':>6}{'gap_cap%':>10}{'gap_blend%':>11}{'gap of means cap/blend':>25}{'mean diff':>10}{'95% CI':>20}{'better/worse/same':>19}{'Wilcoxon p':>12}")
for lf in sorted(glob.glob(os.path.join(D, 'labels', '*_C*.npz'))):
    m = re.match(r'(\w+?)_C(\d+)\.npz', os.path.basename(lf))
    ds, C = m.group(1), int(m.group(2))
    hgs = np.load(lf)['hgs'].astype(float)
    ok = ~np.isnan(hgs)
    fc = os.path.join(D, f'test_{ds}_C{C}_capacity.npz')
    gs = sorted(glob.glob(os.path.join(D, f'test_{ds}_C{C}_blend*.npz')))
    if not os.path.exists(fc) or not gs or ok.sum() == 0:
        continue
    cap = np.load(fc)['student'].astype(float)[:len(hgs)]
    zb = np.load(gs[0])
    h = float(zb['h'])
    bl = zb['student'].astype(float)[:len(hgs)]
    cap, bl, hg = cap[ok], bl[ok], hgs[ok]
    ga, gb = 100 * (cap - hg) / hg, 100 * (bl - hg) / hg
    d = ga - gb
    n = len(d)
    boots = np.array([d[rng.integers(0, n, n)].mean() for _ in range(2000)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    be, wo, sa = int((d > 1e-9).sum()), int((d < -1e-9).sum()), int((np.abs(d) <= 1e-9).sum())
    p = float('nan')
    if wilcoxon is not None and be + wo > 0:
        p = wilcoxon(d[np.abs(d) > 1e-9]).pvalue
    gm_a, gm_b = 100 * (cap.mean() - hg.mean()) / hg.mean(), 100 * (bl.mean() - hg.mean()) / hg.mean()
    neg = int((ga < -0.5).sum())
    print(f"{ds:<11}{C:>5}{n:>6}{ga.mean():>10.3f}{gb.mean():>11.3f}{'%.3f / %.3f' % (gm_a, gm_b):>25}{d.mean():>10.3f}{'[%.3f, %.3f]' % (lo, hi):>20}{'%d/%d/%d' % (be, wo, sa):>19}{p:>12.2e}"
          + (f'   <-- {neg} instances beat HGS by >0.5%: HGS label too weak?' if neg > n * 0.02 else ''))
    rows.append((ds, C, h, n, ga.mean(), gb.mean(), gm_a, gm_b, d.mean(), lo, hi, be, wo, sa, p))
if not rows:
    sys.exit('no labelled runs found; run label_boundary.py first')
with open(os.path.join(D, 'boundary_gap_summary.csv'), 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['dataset', 'capacity', 'h', 'n', 'gap_capacity', 'gap_blend', 'gapofmeans_capacity', 'gapofmeans_blend',
                'mean_diff', 'ci_lo', 'ci_hi', 'better', 'worse', 'same', 'wilcoxon_p'])
    w.writerows(rows)
print('\nsaved', os.path.join(D, 'boundary_gap_summary.csv'))
