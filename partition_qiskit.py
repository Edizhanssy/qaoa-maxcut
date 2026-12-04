from math import pi
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
import numpy as np
from math import sin
from qiskit import transpile
from qiskit.quantum_info import Operator
from scipy.optimize import minimize
from graph_partition import partition_diagonal
from graph_partition import balanced_min_cut

def pairs(n):
    edges = []

    for i in range(n):
        for j in range(i+1, n):
            edges.append((i+1, j+1))

    return edges


def is_edge(i, j, edges):
    # is (i,j) couple an edge?
    for k, l in edges:
        if (i == k and j == l) or (i == l and j == k):
            return True
    return False

def add_cost_layer(qc, n, edges, P, gamma):

    pair = pairs(n)
    for i, j in pair:
        istrue = is_edge(i, j, edges)
        if istrue:
            angle = gamma * (P - 1)
        else:
            angle = gamma * P
        qc.rzz(angle, i-1, j-1)

    return qc

def partition_circuit(n, edges, P, gammas, betas):
    if len(gammas) != len(betas):
        raise ValueError("gammas and betas must have the same length p")

    qc = QuantumCircuit(n)
    qc.h(range(n))                       # H on every qubit (only once)

    for gamma, beta in zip(gammas, betas):   # p layers
        qc = add_cost_layer(qc, n, edges, P, gamma)
        qc.rx(2 * beta, range(n))            # mixer on every qubit
    return qc

def expected_cost(n, edges, P, gammas, betas):
    qc = partition_circuit(n, edges, P, gammas, betas)
    probs = Statevector(qc).probabilities()
    return float(np.dot(probs, partition_diagonal(n, edges, P)))

def optimize_partition(n, edges, P, layers, n_starts=20, seed=0):
    rng = np.random.default_rng(seed)      # reproducible random starts

    def pos_f(x):
        return expected_cost(n, edges, P, x[:layers], x[layers:])

    best_f = np.inf
    best_gammas, best_betas = None, None

    for _ in range(n_starts):
        gammas0 = rng.uniform(0, pi, layers)       # p values in [0, pi]
        betas0 = rng.uniform(0, pi / 2, layers)    # p values in [0, pi/2]
        x0 = np.concatenate([gammas0, betas0])

        res = minimize(pos_f, x0, method="COBYLA")
        f = res.fun

        if f < best_f:
            best_f = f
            best_gammas, best_betas = res.x[:layers].tolist(), res.x[layers:].tolist()

    return best_f, (best_gammas, best_betas)

def feasible_probability(probs, n):
    # summing the probabilities of keys which has n//2 times 1
    sum_prob = 0
    for x in probs:
        if x.count('1') == n//2:
            sum_prob += probs[x]
    return sum_prob

def optimal_probability(probs, best_all):
    # summing the probabilites on best_all
    sum_prob = 0
    for x in best_all:
        sum_prob += probs.get(x[::-1], 0.0)
    return sum_prob


if __name__ == "__main__":

    n = 4
    #edges = [(1,2), (1,3), (1,4), (2,3), (2,4), (3,4)]
    print(pairs(n))
    pair = pairs(n)
    edges4 = [(1, 2), (2, 3), (3, 4), (4, 1), (1, 3)]
    is_edge(2, 3, edges4)
    print([p for p in pairs(4) if not is_edge(p[0], p[1], edges4)])
    target = np.diag(np.exp(-1j * 0.5 * np.array(partition_diagonal(4, edges4, 2))))
    qc = QuantumCircuit(n)
    qc = add_cost_layer(qc, n, edges4, 2, 0.5)
    print(Operator(qc).equiv(Operator(target)))
    print(qc.draw())
    print(partition_circuit(4, edges4, 2, [0.4], [0.3]).count_ops())
    print(optimize_partition(4, edges4, 2, 1)[0])
    print(optimize_partition(4, edges4, 2, 2)[0])
    f, (gammas, betas) = optimize_partition(4, edges4, 2, 1)
    probs = Statevector(partition_circuit(4, edges4, 2, gammas, betas)).probabilities_dict()
    print(feasible_probability(probs, n))
    best, best_all = balanced_min_cut(n, edges4)
    print(optimal_probability(probs, best_all))




