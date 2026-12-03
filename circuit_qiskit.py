from math import pi
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector
from maxcut_bruteforce import cost_diagonal
import numpy as np
from math import sin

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

worst = 0.0
for gamma in np.linspace(-pi, pi, 13):
    for beta in np.linspace(-pi / 2, pi / 2, 13):
        for n in (2, 3):
            diff = abs(expected_cut(n, [(1, 2)], gamma, beta) - formula(gamma, beta))
            assert diff < 1e-12, (n, gamma, beta, diff)
            worst = max(worst, diff)

print("The biggest difference =", worst)
