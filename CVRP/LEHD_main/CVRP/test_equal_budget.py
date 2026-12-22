##########################################################################################
# Equal-compute test (RQ3, option A), no retraining.
#   Question: with the same number of decoding passes per instance, is it better to run several
#   expert heads once each, or to run ONE head on several rotated/flipped copies of the instance?
#
#   Arm "heads" : head0, head1, head2 on the original instance               -> keep the shortest route
#   Arm "copies": the best single head on the original + 2 symmetric copies  -> keep the shortest route
#
# The best single head is picked per dataset and capacity on the first N_TUNE instances only.
# analyze_equal_budget.py reports results on the remaining instances, so that choice is never
# judged on the instances that made it.
#
#   python test_equal_budget.py quick     # 100 instances, a few minutes: checks that it runs
#   python test_equal_budget.py           # the full test: 5 runs per capacity
#   python analyze_equal_budget.py        # prints the comparison (add "quick" for the quick run)
#
# Finished runs are skipped, so you can stop and restart. Existing scripts and results are untouched.
# Uses VRPModel_kb.py / VRPTester_kb.py. New files go to result/equal_budget/ (or .../quick/).
##########################################################################################

# ---------------- settings: edit these ----------------
DATASETS = ['longtailed']           # also available: 'uniform'
CAPACITIES = [100, 200, 300]        # files also exist for 10, 50, 400, 500
TEST_EPISODES = 10000               # instances per run
N_TUNE = 2000                       # the first N_TUNE instances only pick the best single head
BATCH_SIZE = 2500                   # lower it if you hit CUDA out of memory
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
import logging
import time
import numpy as np
import torch
from CVRP.LEHD_main.utils.utils import create_logger
from CVRP.LEHD_main.CVRP.VRPTester_kb import VRPTester as Tester

QUICK = len(sys.argv) > 1 and sys.argv[1] == 'quick'
if len(sys.argv) > 1 and not QUICK:
    sys.exit('usage: python test_equal_budget.py [quick]')
if QUICK:
    TEST_EPISODES, N_TUNE, BATCH_SIZE = 100, 30, 100

b = os.path.abspath("..").replace('\\', '/')
DATA = {
    'uniform':    lambda C: b + f'/data/testset/demand_uniform/vrp100_C{C}_test_hgs_time_0h.txt',
    'longtailed': lambda C: b + f'/data/testset/demand_longtailed/vrp100_train_hgs_n10000_C{C}_non_uniform_demand_LongTailed.txt',
}
OUT_DIR = os.path.join('result', 'equal_budget', 'quick') if QUICK else os.path.join('result', 'equal_budget')

# Symmetries of the unit square: every distance, and so every route length, is unchanged.
COPIES = {
    'orig':   lambda xy: xy,
    'rot180': lambda xy: 1.0 - xy,                 # (x, y) -> (1-x, 1-y)
    'flipxy': lambda xy: xy.flip(-1),              # (x, y) -> (y, x)
}
HEADS = ['head0', 'head1', 'head2']


def out_path(dataset, C, head, copy):
    return os.path.join(OUT_DIR, f'{dataset}_C{C}_{head}_{copy}.npz')


def run_one(dataset, C, head, copy):
    out = out_path(dataset, C, head, copy)
    if os.path.exists(out):
        print('skip (already done):', out)
        return
    env_params = {'mode': 'test', 'data_path': DATA[dataset](C), 'sub_path': False, 'RRC_budget': 0}
    model_params = {'mode': 'test', 'embedding_dim': 192, 'sqrt_embedding_dim': 192 ** (1 / 2),
                    'decoder_layer_num': 6, 'qkv_dim': 16, 'head_num': 12, 'ff_hidden_dim': 512,
                    'route_by': head, 'blend_halfwidth': 20.0, 'ref_mean_demand': 5.0}
    tester_params = {'use_cuda': torch.cuda.is_available(), 'cuda_device_num': CUDA_DEVICE_NUM,
                     'test_episodes': TEST_EPISODES, 'test_batch_size': BATCH_SIZE,
                     'model_load': {'path': './' + MODEL_LOAD_PATH, 'epoch': MODEL_LOAD_EPOCH}}
    logging.getLogger('root').info(f'=== EQUAL_BUDGET dataset={dataset} C={C} {head} {copy}')
    tester = Tester(env_params=env_params, model_params=model_params, tester_params=tester_params)

    # Transform the coordinates in memory, right after the tester loads the instances,
    # and time only what follows the loading.
    load = tester.env.load_raw_data
    clock = {}

    def load_then_transform(*args, **kwargs):
        load(*args, **kwargs)
        tester.env.raw_data_nodes = COPIES[copy](tester.env.raw_data_nodes)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        clock['start'] = time.time()

    tester.env.load_raw_data = load_then_transform
    tester.run()
    seconds = time.time() - clock['start']

    demand = tester.env.raw_data_demand[:TEST_EPISODES].sum(dim=1).cpu().numpy()
    tmp = out + '.tmp.npz'                         # written whole, then renamed: a stopped run leaves no half file
    np.savez(tmp, student=tester.inst_student, hgs=tester.inst_opt, total_demand=demand, capacity=C,
             head=head, copy=copy, dataset=dataset, seconds=seconds, n_tune=N_TUNE)
    os.replace(tmp, out)
    g = 100 * (tester.inst_student - tester.inst_opt) / tester.inst_opt
    print(f'{dataset} C={C} {head} {copy}: mean per-instance gap={g.mean():.4f}%  n={len(g)}  {seconds:.0f} s  saved {out}')
    del tester
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def best_single_head(dataset, C):
    """Head with the lowest mean gap on the first N_TUNE instances (original coordinates)."""
    gaps = []
    for head in HEADS:
        z = np.load(out_path(dataset, C, head, 'orig'))
        s, h = z['student'][:N_TUNE].astype(float), z['hgs'][:N_TUNE].astype(float)
        gaps.append((100 * (s - h) / h).mean())
    k = int(np.argmin(gaps))
    print(f'{dataset} C={C}: best single head on the first {N_TUNE} = {HEADS[k]}  (gaps {", ".join("%.3f" % g for g in gaps)})')
    return HEADS[k]


if __name__ == '__main__':
    os.makedirs(OUT_DIR, exist_ok=True)
    create_logger(log_file={'desc': 'test_equal_budget', 'filename': 'log.txt'})
    for dataset in DATASETS:
        for C in CAPACITIES:
            for head in HEADS:
                run_one(dataset, C, head, 'orig')
            head = best_single_head(dataset, C)
            for copy in ('rot180', 'flipxy'):
                run_one(dataset, C, head, copy)
    print('done. next: python analyze_equal_budget.py' + (' quick' if QUICK else ''))
