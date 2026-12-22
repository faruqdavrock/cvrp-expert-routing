# Paired analysis of hard capacity routing vs Entmax blending (H5), no HGS labels needed.
#   python analyze_boundary.py tune   -> table per (C, h); writes result/boundary/best_h.txt
#   python analyze_boundary.py test   -> paired test per (dataset, C) at the chosen h; writes result/boundary/boundary_summary.csv
# diff = 100 * (cost_capacity - cost_blend) / cost_capacity per instance, so a positive value means blending is better.
import csv, glob, os, re, sys
import numpy as np
try:
    from scipy.stats import wilcoxon
except Exception:
    wilcoxon = None

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'result', 'boundary')
stage = sys.argv[1] if len(sys.argv) > 1 else ''
if stage not in ('tune', 'test'):
    sys.exit('usage: python analyze_boundary.py tune|test')
rng = np.random.default_rng(0)


def paired(a, b):
    d = 100.0 * (a - b) / a
    n = len(d)
    boots = np.array([d[rng.integers(0, n, n)].mean() for _ in range(2000)])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    better, worse, same = int((d > 1e-9).sum()), int((d < -1e-9).sum()), int((np.abs(d) <= 1e-9).sum())
    p = float('nan')
    if wilcoxon is not None and better + worse > 0:
        p = wilcoxon(d[np.abs(d) > 1e-9]).pvalue
    return d, lo, hi, better, worse, same, p


rows = []
if stage == 'tune':
    print(f"{'C':>5}{'h':>6}{'n':>7}{'mean diff %':>13}{'95% CI':>22}{'better/worse/same':>20}")
    score = {}
    for f in sorted(glob.glob(os.path.join(D, 'tune_uniform_C*_capacity.npz'))):
        C = int(re.search(r'_C(\d+)_capacity', f).group(1))
        cap = np.load(f)['student'].astype(float)
        for g in sorted(glob.glob(os.path.join(D, f'tune_uniform_C{C}_blend*.npz'))):
            z = np.load(g)
            h = float(z['h'])
            bl = z['student'].astype(float)
            assert len(bl) == len(cap), 'instance counts differ'
            d, lo, hi, be, wo, sa, p = paired(cap, bl)
            print(f"{C:>5}{h:>6g}{len(d):>7}{d.mean():>13.4f}{'[%.4f, %.4f]' % (lo, hi):>22}{'%d/%d/%d' % (be, wo, sa):>20}")
            score.setdefault(h, []).append(d.mean())
            rows.append((C, h, len(d), d.mean(), lo, hi, be, wo, sa, p))
    if not rows:
        sys.exit('no tune runs found in ' + D)
    print('\nmean of the mean diff over the tuning capacities, per h:')
    for h in sorted(score):
        print(f'  h={h:g}: {np.mean(score[h]):.4f}  ({len(score[h])} capacities)')
    best = max(score, key=lambda h: np.mean(score[h]))
    open(os.path.join(D, 'best_h.txt'), 'w').write(f'{best:g}\n')
    print(f'\nbest h = {best:g}  (saved to best_h.txt; test_boundary.py test will use it)')
    with open(os.path.join(D, 'tune_summary.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['capacity', 'h', 'n', 'mean_diff_pct', 'ci_lo', 'ci_hi', 'better', 'worse', 'same', 'wilcoxon_p'])
        w.writerows(rows)
else:
    print(f"{'dataset':<11}{'C':>5}{'h':>6}{'n':>7}{'mean diff %':>13}{'median':>9}{'95% CI':>22}{'better/worse/same':>20}{'Wilcoxon p':>12}")
    for f in sorted(glob.glob(os.path.join(D, 'test_*_capacity.npz'))):
        m = re.search(r'test_(\w+?)_C(\d+)_capacity', os.path.basename(f))
        ds, C = m.group(1), int(m.group(2))
        gs = sorted(glob.glob(os.path.join(D, f'test_{ds}_C{C}_blend*.npz')))
        if not gs:
            continue
        cap = np.load(f)['student'].astype(float)
        z = np.load(gs[0])
        h = float(z['h'])
        bl = z['student'].astype(float)
        assert len(bl) == len(cap), 'instance counts differ'
        d, lo, hi, be, wo, sa, p = paired(cap, bl)
        print(f"{ds:<11}{C:>5}{h:>6g}{len(d):>7}{d.mean():>13.4f}{np.median(d):>9.4f}{'[%.4f, %.4f]' % (lo, hi):>22}{'%d/%d/%d' % (be, wo, sa):>20}{p:>12.2e}")
        rows.append((ds, C, h, len(d), d.mean(), np.median(d), lo, hi, be, wo, sa, p))
    if not rows:
        sys.exit('no test runs found in ' + D)
    with open(os.path.join(D, 'boundary_summary.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['dataset', 'capacity', 'h', 'n', 'mean_diff_pct', 'median_diff_pct', 'ci_lo', 'ci_hi', 'better', 'worse', 'same', 'wilcoxon_p'])
        w.writerows(rows)
    print('\nsaved', os.path.join(D, 'boundary_summary.csv'), '| diff > 0 means blending is better than the hard switch; controls (C=120, 380) should show 0 / same = n')
