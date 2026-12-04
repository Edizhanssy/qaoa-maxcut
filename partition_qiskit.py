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
    # Experiments E-H for balanced graph partitioning.
    # This block was written by the AI assistant, see the README.
    import time

    from circuit_qiskit import qaoa_circuit
    from graph_partition import min_partition_cost

    start = time.time()

    edges4 = [(1, 2), (2, 3), (3, 4), (4, 1), (1, 3)]                    # square with one diagonal
    edges6 = [(1, 2), (2, 3), (1, 3), (4, 5), (5, 6), (4, 6), (3, 4)]    # two triangles joined by edge 3-4
    graphs = {4: edges4, 6: edges6}

    cache = {}

    def run(n, P, layers):
        # Optimize once per (graph, weight, layers) and keep everything that is reported.
        key = (n, P, layers)
        if key not in cache:
            edges = graphs[n]
            f, (gammas, betas) = optimize_partition(n, edges, P, layers)
            qc = partition_circuit(n, edges, P, gammas, betas)
            probs = Statevector(qc).probabilities_dict()
            best, best_all = balanced_min_cut(n, edges)
            cache[key] = {
                "f": f,
                "gammas": gammas,
                "betas": betas,
                "qc": qc,
                "feasible": feasible_probability(probs, n),
                "optimal": optimal_probability(probs, best_all),
            }
        return cache[key]

    def report(label, r):
        print(f"  {label} | F = {r['f']:.4f} | P(feasible) = {r['feasible']:.4f} | P(optimal) = {r['optimal']:.4f}"
              f" | depth: {r['qc'].depth()} | two-qubit gates: {r['qc'].num_nonlocal_gates()}")

    # Experiment E: how many layers does the 4-vertex graph need?
    print("Experiment E: layers (4 vertices, P = 2)")
    print("  brute force, balanced minimum cut:", balanced_min_cut(4, edges4))
    for layers in (1, 2, 3):
        report(f"layers = {layers}", run(4, 2, layers))

    # Experiment F: the penalty weight, below, at and above the threshold, and far above it.
    print("Experiment F: penalty weight (2 layers)")
    for n, weights in ((4, (0.5, 1, 2)), (6, (0.5, 2, 5, 20))):
        best, best_all = balanced_min_cut(n, graphs[n])
        print(f"  {n} vertices, balanced minimum cut = {best}")
        for P in weights:
            lowest, lowest_all = min_partition_cost(n, graphs[n], P)
            print(f"  P = {P}: lowest cost {lowest:.1f}, reached only by the balanced optimum: {lowest_all == best_all}")
            report(f"P = {P}", run(n, P, 2))

    # Experiment G: what the penalty costs in gates. One layer, generic angles.
    print("Experiment G: gate count and transpilation (one layer, P = 2)")
    basis = ["cx", "rz", "sx", "x"]

    def line_map(n):
        pairs_on_line = []
        for q in range(n - 1):
            pairs_on_line += [[q, q + 1], [q + 1, q]]    # both directions, see README record 2
        return pairs_on_line

    def ring_map(n):
        return line_map(n) + [[n - 1, 0], [0, n - 1]]

    for n in (4, 6):
        circuits = (
            ("MaxCut   ", qaoa_circuit(n, graphs[n], [0.5], [0.3])),
            ("partition", partition_circuit(n, graphs[n], 2, [0.5], [0.3])),
        )
        for name, circ in circuits:
            row = f"  {n} vertices, {name} | original: depth {circ.depth()}, two-qubit gates {circ.num_nonlocal_gates()}"
            all_equivalent = True
            for target, coupling_map in (("all-to-all", None), ("ring", ring_map(n)), ("line", line_map(n))):
                t = transpile(circ, basis_gates=basis, coupling_map=coupling_map, optimization_level=1, seed_transpiler=1)
                all_equivalent = all_equivalent and Operator.from_circuit(t).equiv(Operator(circ))
                row += f" | {target}: depth {t.depth()}, two-qubit gates {t.num_nonlocal_gates()}"
            print(row, "| equivalent to original:", all_equivalent)

    # Experiment H: more layers on the 6-vertex graph, random starts against a warm start.
    print("Experiment H: layers (6 vertices, P = 2)")
    print("  brute force, balanced minimum cut:", balanced_min_cut(6, edges6))
    for layers in (1, 2, 3):
        report(f"layers = {layers}, 20 random starts", run(6, 2, layers))

    # Warm start: the two-layer optimum plus a third layer with zero angles, then one optimizer run.
    two = run(6, 2, 2)
    x0 = np.array(two["gammas"] + [0.0] + two["betas"] + [0.0])
    res = minimize(lambda x: expected_cost(6, edges6, 2, x[:3], x[3:]), x0, method="COBYLA")
    qc_warm = partition_circuit(6, edges6, 2, res.x[:3].tolist(), res.x[3:].tolist())
    probs_warm = Statevector(qc_warm).probabilities_dict()
    report("layers = 3, warm start      ", {
        "f": res.fun,
        "qc": qc_warm,
        "feasible": feasible_probability(probs_warm, 6),
        "optimal": optimal_probability(probs_warm, balanced_min_cut(6, edges6)[1]),
    })

    print(f"Total time: {time.time() - start:.0f} s")
