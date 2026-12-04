from math import pi
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from maxcut_bruteforce import cost_diagonal
import numpy as np
from math import sin
from qiskit import transpile
from qiskit.quantum_info import Operator
from scipy.optimize import minimize

def qaoa_circuit(n, edges, gammas, betas):
    if len(gammas) != len(betas):
        raise ValueError("gammas and betas must have the same length p")

    qc = QuantumCircuit(n)
    qc.h(range(n))                       # H on every qubit (only once)

    for gamma, beta in zip(gammas, betas):   # p layers
        for i, j in edges:                   # cost layer
            qc.rzz(-gamma, i-1, j-1)
        qc.rx(2 * beta, range(n))            # mixer on every qubit
    return qc


def expected_cut(n, edges, gammas, betas):
    qc = qaoa_circuit(n, edges, gammas, betas)
    probs = Statevector(qc).probabilities()
    return float(np.dot(probs, cost_diagonal(n, edges)))

def formula(gamma, beta):
    return (1 + sin(4 * beta) * sin(gamma)) / 2

def optimize_qaoa(n, edges, p, n_starts=20, seed=0):
    rng = np.random.default_rng(seed)        # reproducible random starts

    def neg_f(x):
        return -expected_cut(n, edges, x[:p], x[p:])

    best_f = -np.inf
    best_gammas, best_betas = None, None

    for _ in range(n_starts):
        gammas0 = rng.uniform(0, pi, p)       # p values in [0, pi]
        betas0 = rng.uniform(0, pi / 2, p)    # p values in [0, pi/2]
        x0 = np.concatenate([gammas0, betas0])

        res = minimize(neg_f, x0, method="COBYLA")
        f = -res.fun

        if f > best_f:
            best_f = f
            best_gammas, best_betas = res.x[:p].tolist(), res.x[p:].tolist()

    return best_f, (best_gammas, best_betas)


if __name__ == "__main__":

    worst = 0.0
    for gamma in np.linspace(-pi, pi, 13):
        for beta in np.linspace(-pi / 2, pi / 2, 13):
            for n in (2, 3):
                diff = abs(expected_cut(n, [(1, 2)], [gamma], [beta]) - formula(gamma, beta))
                assert diff < 1e-12, (n, gamma, beta, diff)
                worst = max(worst, diff)

    print("The biggest difference =", worst)

    edges4 = [(1, 2), (2, 3), (3, 4), (4, 1), (1, 3)]

    print("F(0, 0) =", expected_cut(4, edges4, [0], [0]))

    best_f, best_gamma, best_beta = 0.0, 0.0, 0.0
    for gamma in np.linspace(0, pi, 50):
        for beta in np.linspace(0, pi / 2, 50):
            f = expected_cut(4, edges4, [gamma], [beta])
            if f > best_f:
                best_f, best_gamma, best_beta = f, gamma, beta

    print("best F =", best_f)
    print("gamma =", best_gamma, "beta =", best_beta)
    print("ratio F/4 =", best_f / 4)

    qc4 = qaoa_circuit(4, edges4, [best_gamma], [best_beta])
    d = Statevector(qc4).probabilities_dict()
    print({str(k): round(float(v), 3) for k, v in d.items()})

    counts = Statevector(qc4).sample_counts(10)
    print({str(k): int(v) for k, v in counts.items()})

    basis = ["cx", "rz", "sx", "x"]
    line = [[0, 1], [1, 0], [1, 2], [2, 1], [2, 3], [3, 2]]

    #qc4 = qaoa_circuit(4, edges4, best_gamma, best_beta)

    full = transpile(qc4, basis_gates=basis, optimization_level=1, seed_transpiler=1)
    on_line = transpile(qc4, basis_gates=basis, coupling_map=line, optimization_level=1, seed_transpiler=1)

    for name, circ in [("original", qc4), ("all-to-all", full), ("line", on_line)]:
        print(name, "| depth:", circ.depth(), "| two-qubit gates:", circ.num_nonlocal_gates(), "|", dict(circ.count_ops()))

    print("line circuit equivalent to original:", Operator.from_circuit(on_line).equiv(Operator(qc4)))

    # edges of the ring
    ring = [[0, 1], [1, 0], [1, 2], [2, 1], [2, 3], [3, 2], [3, 0], [0, 3]]

    on_ring = transpile(qc4, basis_gates=basis, coupling_map=ring, optimization_level=1, seed_transpiler=1)

    for name, circ in [("original", qc4), ("ring", on_ring)]:
        print(name, "| depth:", circ.depth(), "| two-qubit gates:", circ.num_nonlocal_gates(), "|", dict(circ.count_ops()))

    print("ring circuit equivalent to original:", Operator.from_circuit(on_ring).equiv(Operator(qc4)))

    # high-layer circuit
    p = 2
    x0 = [best_gamma] * p + [best_beta] * p  # start from the p=1 optimum
    res = minimize(lambda x: -expected_cut(4, edges4, x[:p], x[p:]), x0, method="COBYLA")
    gammas2, betas2 = res.x[:p].tolist(), res.x[p:].tolist()
    f2 = -res.fun

    print(f"p={p} best F =", f2, "| ratio F/4 =", f2 / 4)
    print("gammas =", gammas2, "betas =", betas2)

    qc_multi = qaoa_circuit(4, edges4, gammas2, betas2)
    print("multi-layer | depth:", qc_multi.depth(), "| two-qubit gates:", qc_multi.num_nonlocal_gates())

    # multi-layer circuit with random multi-start optimization
    for p in (1, 2, 3):
        f_p, (gammas_p, betas_p) = optimize_qaoa(4, edges4, p, n_starts=20, seed=0)
        print(f"p={p} | best F = {f_p:.6f} | ratio F/4 = {f_p / 4:.6f}")
        print("   gammas =", np.round(gammas_p, 4).tolist())
        print("   betas  =", np.round(betas_p, 4).tolist())

        qc_p = qaoa_circuit(4, edges4, gammas_p, betas_p)
        print("   depth:", qc_p.depth(), "| two-qubit gates:", qc_p.num_nonlocal_gates())

        probs_p = Statevector(qc_p).probabilities_dict()
        p_opt = probs_p.get("0101", 0.0) + probs_p.get("1010", 0.0)
        print(f"   P(optimal) = P(0101) + P(1010) = {p_opt:.6f}")


