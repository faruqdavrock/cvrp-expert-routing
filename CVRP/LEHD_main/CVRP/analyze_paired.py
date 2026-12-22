# Paired analysis of capacity vs ratio routing from result/paired/*.npz  (run: python analyze_paired.py)
import glob, os, sys
import numpy as np
try:
    from scipy.stats import wilcoxon
except Exception:
    wilcoxon = None
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'result', 'paired')
rng = np.random.default_rng(0)
rows = []
print(f"{'dataset':<11}{'C':>5}{'n':>7}{'gap_cap%':>10}{'gap_ratio%':>11}{'mean diff':>10}{'median':>9}{'95% CI (bootstrap)':>22}{'better/worse/same':>20}{'Wilcoxon p':>12}")
for f in sorted(glob.glob(os.path.join(D, '*_capacity.npz'))):
    g = f.replace('_capacity.npz', '_ratio.npz')
    if not os.path.exists(g):
        continue
    a, b = np.load(f), np.load(g)
    assert np.allclose(a['hgs'], b['hgs']), 'instances differ between the two runs'
    h = a['hgs'].astype(float)
    ga = 100 * (a['student'] - h) / h          # per-instance gap, capacity routing
    gb = 100 * (b['student'] - h) / h          # per-instance gap, ratio routing
    d = ga - gb                                # > 0: ratio routing better on that instance
    n = len(d)
    boots = np.array([d[rng.integers(0, n, n)].mean() for _ in range(2000)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    better, worse, same = int((d > 1e-9).sum()), int((d < -1e-9).sum()), int((np.abs(d) <= 1e-9).sum())
    p = float('nan')
    if wilcoxon is not None and better + worse > 0:
        p = wilcoxon(d[np.abs(d) > 1e-9]).pvalue
    cap = int(a['capacity'])
    ds = os.path.basename(f).split('_')[0]
    print(f"{ds:<11}{cap:>5}{n:>7}{ga.mean():>10.3f}{gb.mean():>11.3f}{d.mean():>10.3f}{np.median(d):>9.3f}{'[%.3f, %.3f]' % (lo, hi):>22}{'%d/%d/%d' % (better, worse, same):>20}{p:>12.2e}")
    rows.append((ds, cap, n, ga.mean(), gb.mean(), d.mean(), np.median(d), lo, hi, better, worse, same, p))
if not rows:
    print('no paired runs found in', D); sys.exit()
import csv
with open(os.path.join(D, 'paired_summary.csv'), 'w', newline='') as fh:
    w = csv.writer(fh)
    w.writerow(['dataset', 'capacity', 'n', 'gap_capacity', 'gap_ratio', 'mean_diff', 'median_diff', 'ci_lo', 'ci_hi', 'better', 'worse', 'same', 'wilcoxon_p'])
    w.writerows(rows)
print('\nsaved', os.path.join(D, 'paired_summary.csv'), '| diff = gap(capacity) - gap(ratio), so a positive value means ratio routing is better')
