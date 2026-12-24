# Compare an estimate with the known OD flows of the synthetic example.
# Run from the transit_flow_estimation folder after the estimation has finished:
#   python3 ../example_synthetic/compare_with_truth.py

import glob
import os
import re
import sys
import numpy as np

truth_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'truth')
sys.path.insert(0, os.getcwd())
from TimeExpandedNetwork import TimeExpandedNetwork

tn = TimeExpandedNetwork()
in_vehicle = np.array([link[4] != 'WT' for link in tn.links_exp])


def iteration(name):
	return int(re.findall(r'_iteration_(\d+)\.npy$', name)[0])


def error(estimate, truth):
	return 100 * np.abs(estimate - truth).sum() / truth.sum()


def by_10_min(flow):
	N, _, T = flow.shape
	return flow.reshape(N, N, T // 10, 10).sum(axis=3)


od_true = np.load(os.path.join(truth_dir, 'od_flow.npy'))
link_true = np.load(os.path.join(truth_dir, 'link_combined_flow.npy'))[in_vehicle]

print()
print('Average error (%)')
print('round  riders per vehicle  trips, full hour  trips, by 10 min')
for name in sorted(glob.glob('results/dynamic/od_flow_upper_level_iteration_*.npy'), key=iteration):
	k = iteration(name)
	link_file = 'results/dynamic/link_combined_flow_upper_level_iteration_%d.npy' % k
	if not os.path.exists(link_file):
		continue
	od = np.load(name)
	link = np.load(link_file)[in_vehicle]
	print('%5d  %18.1f  %16.1f  %16.1f' % (k + 1, error(link, link_true),
		error(od.sum(axis=2), od_true.sum(axis=2)), error(by_10_min(od), by_10_min(od_true))))
