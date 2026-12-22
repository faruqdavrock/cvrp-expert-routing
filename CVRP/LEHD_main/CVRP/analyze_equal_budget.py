# Several heads vs several copies at the same number of decoding passes.
# Reads result/equal_budget/*.npz (written by test_equal_budget.py).   run: python analyze_equal_budget.py [quick]
# All numbers below come from the held-out instances (after the first N_TUNE, which only pick heads).
import csv
import glob
import os
import sys
import numpy as np
try:
    from scipy.stats import wilcoxon
except Exception:
    wilcoxon = None

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'result')
QUICK = len(sys.argv) > 1 and sys.argv[1] == 'quick'
D = os.path.join(HERE, 'equal_budget', 'quick') if QUICK else os.path.join(HERE, 'equal_budget')
HEADS = ['head0', 'head1', 'head2']
COPIES = ['orig', 'rot180', 'flipxy']
rng = np.random.default_rng(0)


def ci(d, n_boot=2000):
    n = len(d)
    m = np.array([d[rng.integers(0, n, n)].mean() for _ in range(n_boot)])
    return np.percentile(m, [2.5, 97.5])


def pval(d):
    nz = d[np.abs(d) > 1e-4]          # gaps are in %; smaller differences are float32 rounding
    return float(wilcoxon(nz).pvalue) if wilcoxon is not None and len(nz) else float('nan')


rows = []
keys = sorted({tuple(os.path.basename(f).split('_')[:2]) for f in glob.glob(os.path.join(D, '*.npz'))
               if not f.endswith('.tmp.npz')}, key=lambda k: (k[0], int(k[1][1:])))
for ds, cs in keys:
    C = int(cs[1:])
    load = lambda head, copy: os.path.join(D, f'{ds}_C{C}_{head}_{copy}.npz')
    if not all(os.path.exists(load(h, 'orig')) for h in HEADS):
        print(f'{ds} C={C}: not all three heads are finished, skipped')
        continue
    Z = {h: np.load(load(h, 'orig')) for h in HEADS}
    hgs = Z['head0']['hgs'].astype(float)
    n_tune = int(Z['head0']['n_tune'])
    for h in HEADS:
        assert len(Z[h]['hgs']) == len(hgs) and np.allclose(Z[h]['hgs'], hgs, rtol=1e-4), 'instances differ between runs'
    gap = {h: 100 * (Z[h]['student'].astype(float) - hgs) / hgs for h in HEADS}
    order = sorted(HEADS, key=lambda h: gap[h][:n_tune].mean())        # ranked on the tuning part only
    best = order[0]
    if not all(os.path.exists(load(best, c)) for c in COPIES):
        print(f'{ds} C={C}: copies of {best} are not finished, skipped')
        continue
    ZC = [np.load(load(best, c)) for c in COPIES]
    for z in ZC:                                                        # symmetry must keep the HGS route length
        assert np.allclose(z['hgs'], hgs, rtol=1e-4), 'a copy changed the reference route length'
    gc = [100 * (z['student'].astype(float) - hgs) / hgs for z in ZC]
    t = slice(n_tune, None)

    # rules that need one pass, rebuilt from the three forced heads
    ceff = C * 5.0 * 100 / Z['head0']['total_demand'].astype(float)
    pick = lambda c: np.where(c <= 163, 0, np.where(c <= 326, 1, 2))
    G = np.stack([gap[h] for h in HEADS])
    rule_cap = G[pick(np.full(len(hgs), float(C))), np.arange(len(hgs))]
    rule_ratio = G[pick(ceff), np.arange(len(hgs))]

    print(f'\n=== {ds}  C={C}  held-out n={len(hgs[t])}  (best single head, picked on the first {n_tune}: {best})')
    print('  1 pass : ' + '  '.join(f'{h} {gap[h][t].mean():.3f}%' for h in HEADS)
          + f'  | capacity rule {rule_cap[t].mean():.3f}%  ratio rule {rule_ratio[t].mean():.3f}%')
    for K in (2, 3):
        heads = np.min([gap[h] for h in order[:K]], axis=0)[t]
        copies = np.min(gc[:K], axis=0)[t]
        d = copies - heads                                              # > 0: several heads are better
        lo, hi = ci(d)
        sec_h = sum(float(Z[h]['seconds']) for h in order[:K])
        sec_c = sum(float(z['seconds']) for z in ZC[:K])
        rows.append(dict(dataset=ds, capacity=C, passes=K, n=len(d), best_head=best, heads='+'.join(order[:K]),
                         gap_best_head=gap[best][t].mean(), gap_capacity_rule=rule_cap[t].mean(),
                         gap_ratio_rule=rule_ratio[t].mean(), gap_heads=heads.mean(), gap_copies=copies.mean(),
                         diff=d.mean(), ci_lo=lo, ci_hi=hi, heads_better=int((d > 1e-4).sum()),
                         copies_better=int((d < -1e-4).sum()), p=pval(d), sec_heads=sec_h, sec_copies=sec_c))
        print(f'  {K} passes: heads {heads.mean():.3f}%  copies {copies.mean():.3f}%  copies-heads {d.mean():+.3f} '
              f'[{lo:+.3f}, {hi:+.3f}]  time {sec_h:.0f} s vs {sec_c:.0f} s')

    old = os.path.join(HERE, 'paired', f'{ds}_C{C}_ratio.npz')          # check against your earlier ratio run
    if os.path.exists(old):
        z = np.load(old)
        m = min(len(z['student']), len(hgs))
        same = np.isclose(z['student'][:m], (hgs * (1 + rule_ratio / 100))[:m], rtol=1e-4).mean()
        print(f'  check  : ratio rule rebuilt from forced heads matches the earlier ratio run on {100 * same:.1f}% of instances')

if not rows:
    sys.exit('no finished comparison found in ' + D)

# Holm correction across the main comparisons (3 passes)
main = [r for r in rows if r['passes'] == 3]
run = 0.0
for i, r in enumerate(sorted(main, key=lambda r: r['p'])):
    run = max(run, min(1.0, r['p'] * (len(main) - i)))
    r['p_holm'] = run
print('\nMain comparison (3 passes). diff = gap(copies) - gap(heads): positive means several heads are better')
for r in main:
    word = 'heads better' if r['ci_lo'] > 0 else 'copies better' if r['ci_hi'] < 0 else 'no clear difference'
    print(f"  {r['dataset']} C={r['capacity']}: {r['diff']:+.3f} points [{r['ci_lo']:+.3f}, {r['ci_hi']:+.3f}]  "
          f"Wilcoxon p (Holm)={r['p_holm']:.2e}  -> {word}")
if QUICK:
    print('  (quick run: far too few instances to conclude anything)')
out = os.path.join(D, 'equal_budget_summary.csv')
with open(out, 'w', newline='') as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]) + ['p_holm'], restval='')
    w.writeheader()
    w.writerows(rows)
print('saved', out)
