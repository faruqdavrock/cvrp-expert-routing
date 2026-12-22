##########################################################################################
# HGS labels (PyHygese) for the boundary test instances, so H5 can be reported as a gap to HGS.
# Same recipe as the repo's generator (vrp_100_fix_capacity_demand_change_non_uniform2.py):
#   coordinates x 10000, hgs.AlgorithmParameters(timeLimit=...), cost / 10000.
# Labels the FIRST N_LABEL instances of result/boundary/data/{dataset}_C{C}_test.txt, which are the
# first N_LABEL student costs saved by test_boundary.py (same order).
#
#   python label_boundary.py            # runs everything below with a worker pool
# Safe to stop and restart: finished instances are kept in result/boundary/labels/*.npz.
# Check first that  python -c "import hygese"  works in this Python.
##########################################################################################

# ---------------- settings: edit these ----------------
CAPACITIES = [163, 175, 326]
DATASETS = ['uniform', 'longtailed']
N_LABEL = 1000
TIME_LIMIT = 10          # seconds per instance (the repo's own labels used 20)
N_WORKERS = 7            # one HGS run per core; 8 physical cores on an i7-11800H, leave one free
SAVE_EVERY = 100
# -------------------------------------------------------

import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, 'result', 'boundary', 'data')
LAB_DIR = os.path.join(HERE, 'result', 'boundary', 'labels')


def parse_line(line):
    p = line.strip().split(',')
    di, ci, ki, mi, si = p.index('depot'), p.index('customer'), p.index('capacity'), p.index('demand'), p.index('cost')
    depot = [float(p[di + 1]), float(p[di + 2])]
    cust = [float(v) for v in p[ci + 1:ki]]
    cap = int(float(p[ki + 1]))
    dem = [int(v) for v in p[mi + 1:si]]
    if dem[0] != 0 or len(dem) == len(cust) // 2:      # make sure the depot demand 0 is first
        dem = [0] + dem
    xy = np.concatenate([np.array(depot)[None, :], np.array(cust).reshape(-1, 2)], axis=0)
    return xy, np.array(dem), cap


def solve(task):
    """Worker: returns (index, hgs cost) for one instance line. hygese is imported here so the parser can be tested without it."""
    idx, line = task
    import hygese as hgs
    xy, dem, cap = parse_line(line)
    assert len(dem) == len(xy), 'demand and coordinate counts differ'
    xy = xy * 10000
    ap = hgs.AlgorithmParameters(timeLimit=TIME_LIMIT)
    solver = hgs.Solver(parameters=ap, verbose=False)
    data = dict(x_coordinates=xy[:, 0], y_coordinates=xy[:, 1], demands=dem, vehicle_capacity=cap, depot=0)
    res = solver.solve_cvrp(data)
    return idx, res.cost / 10000


def label_one(pool, dataset, C):
    out = os.path.join(LAB_DIR, f'{dataset}_C{C}.npz')
    src = os.path.join(DATA_DIR, f'{dataset}_C{C}_test.txt')
    with open(src) as f:
        lines = [next(f) for _ in range(N_LABEL)]
    costs = np.full(N_LABEL, np.nan)
    if os.path.exists(out):
        costs = np.load(out)['hgs'].astype(float)
        if len(costs) != N_LABEL:
            costs = np.full(N_LABEL, np.nan)
    todo = [(i, lines[i]) for i in range(N_LABEL) if np.isnan(costs[i])]
    print(f'{dataset} C={C}: {N_LABEL - len(todo)} done, {len(todo)} to label', flush=True)
    if not todo:
        return
    t0, n = time.time(), 0
    for idx, cost in pool.imap_unordered(solve, todo, chunksize=1):
        costs[idx] = cost
        n += 1
        if n % SAVE_EVERY == 0 or n == len(todo):
            np.savez(out, hgs=costs, capacity=C, dataset=dataset, time_limit=TIME_LIMIT)
            el = time.time() - t0
            print(f'  {dataset} C={C}: {n}/{len(todo)}  elapsed {el/60:.1f} min  eta {(len(todo)-n)*el/n/60:.1f} min', flush=True)


if __name__ == '__main__':
    try:
        import hygese  # noqa: F401
    except Exception as e:
        sys.exit(f'cannot import hygese in this Python: {e}')
    os.makedirs(LAB_DIR, exist_ok=True)
    import multiprocessing as mp
    with mp.Pool(N_WORKERS) as pool:
        for dataset in DATASETS:
            for C in CAPACITIES:
                label_one(pool, dataset, C)
    print('done. Next: python analyze_boundary_gap.py')
