from math import pi, sin

import numpy as np
import pytest
from qiskit import transpile
from qiskit.quantum_info import Operator

from circuit_qiskit import expected_cut, optimize_qaoa, qaoa_circuit
from maxcut_bruteforce import brute_force

SQUARE = [(1, 2), (2, 3), (3, 4), (4, 1), (1, 3)]
ANGLES = [(0.0, 0.0), (pi / 2, pi / 8), (0.7, 0.3), (-1.1, 0.9), (2.5, -0.4)]

BASIS = ["cx", "rz", "sx", "x"]
LINE = [[0, 1], [1, 0], [1, 2], [2, 1], [2, 3], [3, 2]]
RING = LINE + [[3, 0], [0, 3]]


def single_edge_formula(gamma, beta):
    return (1 + sin(4 * beta) * sin(gamma)) / 2


@pytest.mark.parametrize("gamma, beta", ANGLES)
@pytest.mark.parametrize("n", [2, 3])
def test_single_edge_matches_closed_form(n, gamma, beta):
    # n = 3 adds an idle vertex, which must not change the score.
    # This is the test that exposed the bit-ordering bug.
    score = expected_cut(n, [(1, 2)], [gamma], [beta])
    assert score == pytest.approx(single_edge_formula(gamma, beta), abs=1e-12)


def test_start_state_scores_half_the_edges():
    assert expected_cut(4, SQUARE, [0.0], [0.0]) == pytest.approx(len(SQUARE) / 2, abs=1e-12)


def test_layer_with_zero_angles_changes_nothing():
    one_layer = expected_cut(4, SQUARE, [0.577], [0.321])
    two_layers = expected_cut(4, SQUARE, [0.577, 0.0], [0.321, 0.0])
    assert two_layers == pytest.approx(one_layer, abs=1e-12)


def test_score_never_exceeds_brute_force_optimum():
    best, _ = brute_force(4, SQUARE)
    rng = np.random.default_rng(0)
    for _ in range(50):
        gammas = rng.uniform(-pi, pi, 2)
        betas = rng.uniform(-pi, pi, 2)
        score = expected_cut(4, SQUARE, gammas, betas)
        assert -1e-12 <= score <= best + 1e-12


def test_unequal_parameter_lists_are_rejected():
    with pytest.raises(ValueError):
        qaoa_circuit(2, [(1, 2)], [0.1, 0.2], [0.3])


@pytest.mark.parametrize("p", [1, 2, 3])
def test_each_layer_adds_one_gate_per_edge(p):
    qc = qaoa_circuit(4, SQUARE, [0.1] * p, [0.2] * p)
    assert qc.num_nonlocal_gates() == p * len(SQUARE)


def test_optimizer_finds_single_layer_optimum():
    best_f, (gammas, betas) = optimize_qaoa(4, SQUARE, 1, n_starts=5, seed=0)
    assert best_f == pytest.approx(3.2371, abs=1e-3)
    assert len(gammas) == 1 and len(betas) == 1


def test_optimizer_is_reproducible_with_a_seed():
    first = optimize_qaoa(4, SQUARE, 1, n_starts=3, seed=1)
    second = optimize_qaoa(4, SQUARE, 1, n_starts=3, seed=1)
    assert first == second


@pytest.mark.parametrize("coupling_map", [LINE, RING], ids=["line", "ring"])
def test_transpiled_circuit_is_equivalent(coupling_map):
    qc = qaoa_circuit(4, SQUARE, [0.577], [0.321])
    transpiled = transpile(
        qc,
        basis_gates=BASIS,
        coupling_map=coupling_map,
        optimization_level=1,
        seed_transpiler=1,
    )
    assert Operator.from_circuit(transpiled).equiv(Operator(qc))


def test_ring_needs_fewer_two_qubit_gates_than_line():
    qc = qaoa_circuit(4, SQUARE, [0.577], [0.321])
    counts = {}
    for name, coupling_map in [("line", LINE), ("ring", RING)]:
        transpiled = transpile(
            qc,
            basis_gates=BASIS,
            coupling_map=coupling_map,
            optimization_level=1,
            seed_transpiler=1,
        )
        counts[name] = transpiled.num_nonlocal_gates()
    assert counts["ring"] < counts["line"]
