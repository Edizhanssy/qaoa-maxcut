from math import pi
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from maxcut_bruteforce import cost_diagonal
import numpy as np
from math import sin
from qiskit import transpile
from qiskit.quantum_info import Operator


def qaoa_circuit(n, edges, gamma, beta):
    qc = QuantumCircuit(n)
    qc.h(range(n))                       # H on every qubit

    for i, j in edges:                   # cost layer
        qc.rzz(-gamma, i-1, j-1)

    qc.rx(2 * beta, range(n))            # mixer on every qubit
    return qc


def expected_cut(n, edges, gamma, beta):
    qc = qaoa_circuit(n, edges, gamma, beta)
    probs = Statevector(qc).probabilities()
    return float(np.dot(probs, cost_diagonal(n, edges)))

def formula(gamma, beta):
    return (1 + sin(4 * beta) * sin(gamma)) / 2


if __name__ == "__main__":

    worst = 0.0
    for gamma in np.linspace(-pi, pi, 13):
        for beta in np.linspace(-pi / 2, pi / 2, 13):
            for n in (2, 3):
                diff = abs(expected_cut(n, [(1, 2)], gamma, beta) - formula(gamma, beta))
                assert diff < 1e-12, (n, gamma, beta, diff)
                worst = max(worst, diff)

    print("The biggest difference =", worst)

    edges4 = [(1, 2), (2, 3), (3, 4), (4, 1), (1, 3)]

    print("F(0, 0) =", expected_cut(4, edges4, 0, 0))

    best_f, best_gamma, best_beta = 0.0, 0.0, 0.0
    for gamma in np.linspace(0, pi, 50):
        for beta in np.linspace(0, pi / 2, 50):
            f = expected_cut(4, edges4, gamma, beta)
            if f > best_f:
                best_f, best_gamma, best_beta = f, gamma, beta

    print("best F =", best_f)
    print("gamma =", best_gamma, "beta =", best_beta)
    print("ratio F/4 =", best_f / 4)

    qc4 = qaoa_circuit(4, edges4, best_gamma, best_beta)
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




