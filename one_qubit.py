from math import pi
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

qc = QuantumCircuit(1)
qc.h(0)
qc.p(-pi/2, 0)
qc.rx(pi/2, 0)

print(Statevector(qc).probabilities())