# Upper-level problem solved with Clarabel, an open-source solver (Apache 2.0).
# https://clarabel.org   Install with: pip install clarabel scipy
#
# This is the same problem as the "gurobi" option in dynamic_schedule_based_ue_model.py:
# find non-negative OD flows whose entry, exit and passby counts are as close as possible
# (least squares) to the measured counts, given od_flow_to_stop_prob from the lower level.
#
# Notation follows dynamic_schedule_based_ue_model.py:
# N: number of stops; T: horizon; C: period of measurements; I = T / C

import numpy as np
import scipy.sparse as sp
import clarabel


def build_count_matrix(od_flow_to_stop_prob, C):
	"""Return a sparse matrix that maps OD flows to counts, and the (q, r, h) of each column.

	Rows: entry counts, exit counts, passby counts; each ordered by period, then stop."""

	N, _, T = od_flow_to_stop_prob.shape[:3]
	I = int(T / C)
	rows, cols, vals, od_index = [], [], [], []

	for q in range(N):
		for r in range(N):
			if q == r:
				continue
			for h in range(T):
				col = len(od_index)
				od_index.append((q, r, h))

				if h // C < I:
					rows.append(N * (h // C) + q)
					cols.append(col)
					vals.append(1.0)

				for i in range(N):
					if i == q:
						continue
					first_row = N * I if i == r else 2 * N * I
					prob = od_flow_to_stop_prob[q, r, h, i]
					for t in range(h + 1, I * C):
						if prob[t] > 0.0001:
							rows.append(first_row + N * (t // C) + i)
							cols.append(col)
							vals.append(prob[t])

	matrix = sp.csc_matrix((vals, (rows, cols)), shape=(3 * N * I, len(od_index)))
	return matrix, od_index


def solve_upper_level_clarabel(od_flow_to_stop_prob, entry_count, exit_count, passby_count, C):
	"""Return the estimated od_flow[q,r,h] and the sum of squared count errors."""

	N, _, T = od_flow_to_stop_prob.shape[:3]
	counts = np.concatenate([entry_count, exit_count, passby_count]).astype(float)
	A, od_index = build_count_matrix(od_flow_to_stop_prob, C)

	# Counts that no OD flow can reach have no effect on the solution. They are left out of
	# the objective, as in the gurobi option.
	used = np.diff(A.tocsr().indptr) > 0
	A, counts = A.tocsr()[used].tocsc(), counts[used]
	m, n = A.shape

	# Variables: [od flows (n), count errors (m)], where count error = A * flow - counts.
	P = sp.block_diag([sp.csc_matrix((n, n)), 2 * sp.identity(m)], format='csc')
	constraints = sp.vstack([
		sp.hstack([A, -sp.identity(m)]),
		sp.hstack([-sp.identity(n), sp.csc_matrix((n, m))])], format='csc')
	rhs = np.concatenate([counts, np.zeros(n)])
	cones = [clarabel.ZeroConeT(m), clarabel.NonnegativeConeT(n)]

	settings = clarabel.DefaultSettings()
	settings.verbose = False
	solution = clarabel.DefaultSolver(P, np.zeros(n + m), constraints, rhs, cones, settings).solve()

	if str(solution.status) not in ('Solved', 'AlmostSolved'):
		raise RuntimeError('Clarabel found no optimal solution: ' + str(solution.status))

	x = np.array(solution.x)
	od_flow = np.zeros((N, N, T))
	for col, (q, r, h) in enumerate(od_index):
		od_flow[q, r, h] = max(x[col], 0.0)

	return od_flow, float(np.sum(x[n:] ** 2))
