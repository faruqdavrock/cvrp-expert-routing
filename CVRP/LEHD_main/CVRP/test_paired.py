##########################################################################################
# Paired capacity-vs-ratio test with per-instance costs saved (no retraining).
# Uses VRPModel_kb.py / VRPTester_kb.py; the original test_multi_capacity.py is untouched.
# Results are appended to result/kb_routing_results.csv (one row per mode x dataset x C).
##########################################################################################

# ---------------- settings: edit these ----------------
ROUTE_MODES = ['capacity', 'ratio']
DATASETS = ['longtailed']
CAPACITIES = [100, 200, 300]       # the capacities where ratio routing changed the gap
TEST_EPISODES = 10000        # 10000 = the full test set; 2000 for a quicker first look
BATCH_SIZE = 2500           # lower it if you hit CUDA out of memory (results do not change)
BLEND_HALFWIDTH = 20.0      # blend two heads within this many capacity units of a cut-off (163, 326)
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
import csv
import numpy as np
import time
import logging
from datetime import datetime

import torch
from CVRP.LEHD_main.utils.utils import create_logger, copy_all_src
from CVRP.LEHD_main.CVRP.VRPTester_kb import VRPTester as Tester

b = os.path.abspath("..").replace('\\', '/')
DATA = {
    'uniform':    lambda C: b + f'/data/testset/demand_uniform/vrp100_C{C}_test_hgs_time_0h.txt',
    'longtailed': lambda C: b + f'/data/testset/demand_longtailed/vrp100_train_hgs_n10000_C{C}_non_uniform_demand_LongTailed.txt',
}
OUT_CSV = os.path.join('result', 'kb_routing_results.csv')

logger_params = {'log_file': {'desc': 'test_paired', 'filename': 'log.txt'}}


OUT_DIR = os.path.join('result', 'paired')
os.makedirs(OUT_DIR, exist_ok=True)


def run_one(route_by, dataset, C):
    out = os.path.join(OUT_DIR, f'{dataset}_C{C}_{route_by}.npz')
    if os.path.exists(out):
        print('skip (already done):', out)
        return
    env_params = {'mode': 'test', 'data_path': DATA[dataset](C), 'sub_path': False, 'RRC_budget': 0}
    model_params = {'mode': 'test', 'embedding_dim': 192, 'sqrt_embedding_dim': 192 ** (1 / 2),
                    'decoder_layer_num': 6, 'qkv_dim': 16, 'head_num': 12, 'ff_hidden_dim': 512,
                    'route_by': route_by, 'blend_halfwidth': BLEND_HALFWIDTH, 'ref_mean_demand': 5.0}
    tester_params = {'use_cuda': torch.cuda.is_available(), 'cuda_device_num': CUDA_DEVICE_NUM,
                     'test_episodes': TEST_EPISODES, 'test_batch_size': BATCH_SIZE,
                     'model_load': {'path': './' + MODEL_LOAD_PATH, 'epoch': MODEL_LOAD_EPOCH}}
    logging.getLogger('root').info(f'=== PAIRED route_by={route_by} dataset={dataset} C={C}')
    tester = Tester(env_params=env_params, model_params=model_params, tester_params=tester_params)
    score_optimal, score_student, gap = tester.run()
    np.savez(out, student=tester.inst_student, hgs=tester.inst_opt, capacity=C, route_by=route_by)
    print(f'{dataset} C={C} {route_by}: gap={gap:.4f}%  n={len(tester.inst_student)}  saved {out}')
    del tester
    torch.cuda.empty_cache()


if __name__ == '__main__':
    create_logger(**logger_params)
    for dataset in DATASETS:
        for C in CAPACITIES:
            for route_by in ROUTE_MODES:
                run_one(route_by, dataset, C)
