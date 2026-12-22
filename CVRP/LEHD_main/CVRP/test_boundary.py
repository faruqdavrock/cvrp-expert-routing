##########################################################################################
# H5 boundary test: hard capacity routing vs Entmax blending near the cut-offs (163, 326).
# NO HGS labels are needed: both modes solve the SAME instances and only the student costs are compared.
# Boundary instances are derived from the existing C=200 test files by rewriting the capacity field
# (customer coordinates and demands do not depend on C). The HGS cost field in the derived files is
# the C=200 value and is MEANINGLESS here: ignore the "gap" printed by the tester, analyze_boundary.py
# never uses it.
#
# Two stages (disjoint instances):
#   python test_boundary.py tune   # 2,000 instances (lines 0-1999), uniform demand, h in {10, 20, 30}
#   python analyze_boundary.py tune   # prints the table and writes result/boundary/best_h.txt
#   python test_boundary.py test   # 8,000 instances (lines 2000-9999), both datasets, capacity vs blend_capacity at best h
#   python analyze_boundary.py test
# Finished runs are skipped, so you can stop and restart.
##########################################################################################

# ---------------- settings: edit these ----------------
TUNE_H = [10.0, 20.0, 30.0]
TUNE_CAPACITIES = [150, 163, 175, 315, 326, 340]
TEST_CAPACITIES = [120, 150, 163, 175, 315, 326, 340, 380]   # 120 and 380 are controls (outside every blend zone: must be identical)
TEST_DATASETS = ['uniform', 'longtailed']
N_TUNE = 2000
N_TEST = 8000
BATCH_SIZE = 2500            # lower it if you hit CUDA out of memory (results do not change)
MODEL_LOAD_PATH = 'result/20250118_221129_train'
MODEL_LOAD_EPOCH = 40
CUDA_DEVICE_NUM = 0
# -------------------------------------------------------

import os
import sys
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128,garbage_collection_threshold:0.8")
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ".")
sys.path.insert(0, "..")
sys.path.insert(0, "../..")
sys.path.insert(0, "../../..")
import numpy as np
import logging

import torch
from CVRP.LEHD_main.utils.utils import create_logger
from CVRP.LEHD_main.CVRP.VRPTester_kb import VRPTester as Tester

b = os.path.abspath("..").replace('\\', '/')
SOURCE = {   # existing 10,000-instance files; only their capacity field is rewritten
    'uniform':    b + '/data/testset/demand_uniform/vrp100_C200_test_hgs_time_0h.txt',
    'longtailed': b + '/data/testset/demand_longtailed/vrp100_train_hgs_n10000_C200_non_uniform_demand_LongTailed.txt',
}
OUT_DIR = os.path.join('result', 'boundary')
DATA_DIR = os.path.join(OUT_DIR, 'data')
os.makedirs(DATA_DIR, exist_ok=True)

logger_params = {'log_file': {'desc': 'test_boundary', 'filename': 'log.txt'}}


def make_data(dataset, C, stage):
    """Write (once) the derived instance file for this dataset, capacity and stage; return its path."""
    path = os.path.join(DATA_DIR, f'{dataset}_C{C}_{stage}.txt').replace('\\', '/')
    if os.path.exists(path):
        return os.path.abspath(path).replace('\\', '/')
    lo, hi = (0, N_TUNE) if stage == 'tune' else (N_TUNE, N_TUNE + N_TEST)
    with open(SOURCE[dataset], 'r') as f:
        lines = f.readlines()[lo:hi]
    out = []
    for line in lines:
        parts = line.split(',')
        i = parts.index('capacity')
        parts[i + 1] = str(C)
        out.append(','.join(parts))
    with open(path, 'w') as f:
        f.writelines(out)
    return os.path.abspath(path).replace('\\', '/')


def run_one(stage, dataset, C, route_by, h):
    tag = 'capacity' if route_by == 'capacity' else f'blend{h:g}'
    out = os.path.join(OUT_DIR, f'{stage}_{dataset}_C{C}_{tag}.npz')
    if os.path.exists(out):
        print('skip (already done):', out)
        return
    n = N_TUNE if stage == 'tune' else N_TEST
    env_params = {'mode': 'test', 'data_path': make_data(dataset, C, stage), 'sub_path': False, 'RRC_budget': 0}
    model_params = {'mode': 'test', 'embedding_dim': 192, 'sqrt_embedding_dim': 192 ** (1 / 2),
                    'decoder_layer_num': 6, 'qkv_dim': 16, 'head_num': 12, 'ff_hidden_dim': 512,
                    'route_by': route_by, 'blend_halfwidth': float(h), 'ref_mean_demand': 5.0}
    tester_params = {'use_cuda': torch.cuda.is_available(), 'cuda_device_num': CUDA_DEVICE_NUM,
                     'test_episodes': n, 'test_batch_size': BATCH_SIZE,
                     'model_load': {'path': './' + MODEL_LOAD_PATH, 'epoch': MODEL_LOAD_EPOCH}}
    logging.getLogger('root').info(f'=== BOUNDARY {stage} {dataset} C={C} {tag}')
    tester = Tester(env_params=env_params, model_params=model_params, tester_params=tester_params)
    tester.run()   # its printed gap vs the C=200 HGS cost is meaningless here
    np.savez(out, student=tester.inst_student, capacity=C, route_by=route_by, h=float(h), dataset=dataset, stage=stage)
    print(f'{stage} {dataset} C={C} {tag}: mean cost={float(np.mean(tester.inst_student)):.4f}  n={len(tester.inst_student)}  saved {out}')
    del tester
    torch.cuda.empty_cache()


def best_h(default=20.0):
    p = os.path.join(OUT_DIR, 'best_h.txt')
    if os.path.exists(p):
        return float(open(p).read().strip())
    print(f'result/boundary/best_h.txt not found, using h={default:g} (run analyze_boundary.py tune first to pick h)')
    return default


if __name__ == '__main__':
    stage = sys.argv[1] if len(sys.argv) > 1 else ''
    if stage not in ('tune', 'test'):
        sys.exit('usage: python test_boundary.py tune|test')
    create_logger(**logger_params)
    if stage == 'tune':
        for C in TUNE_CAPACITIES:
            run_one('tune', 'uniform', C, 'capacity', 0.0)
            for h in TUNE_H:
                run_one('tune', 'uniform', C, 'blend_capacity', h)
    else:
        h = best_h()
        print('test stage uses h =', h)
        for dataset in TEST_DATASETS:
            for C in TEST_CAPACITIES:
                run_one('test', dataset, C, 'capacity', 0.0)
                run_one('test', dataset, C, 'blend_capacity', h)
