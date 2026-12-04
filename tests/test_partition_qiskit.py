from math import comb, pi

import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator, Statevector

from circuit_qiskit import expected_cut
from graph_partition import balanced_min_cut, min_partition_cost, partition_diagonal
from partition_qiskit import (
    add_cost_layer,
    expected_cost,
    feasible_probability,
    is_edge,
    optimal_probability,
    optimize_partition,
    pairs,
    partition_circuit,
)

SQUARE = [(1, 2), (2, 3), (3, 4), (4, 1), (1, 3)]
TWO_TRIANGLES = [(1, 2), (2, 3), (1, 3), (4, 5), (5, 6), (4, 6), (3, 4)]
ANGLES = [(0.0, 0.0), (0.4, 0.3), (0.7, -0.2), (-1.1, 0.9), (2.5, 1.3)]


def test_pairs_lists_every_pair_once():
    assert pairs(4) == [(1, 2), (1, 3), (1, 4), (2, 3), (2, 4), (3, 4)]


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_pairs_count(n):
    assert len(pairs(n)) == n * (n - 1) // 2


def test_is_edge_ignores_the_order_of_the_endpoints():
    # The edge is stored as (4, 1), pairs() produces (1, 4).
    assert is_edge(1, 4, SQUARE)
    assert is_edge(4, 1, SQUARE)


def test_is_edge_checks_the_whole_list():
    # Every edge must be found, not only the first one in the list.
    assert [p for p in pairs(4) if not is_edge(p[0], p[1], SQUARE)] == [(2, 4)]


def test_is_edge_on_a_graph_without_edges():
    assert not is_edge(1, 2, [])


@pytest.mark.parametrize(
    "n, edges, weight, gamma",
    [
        (4, SQUARE, 2, 0.5),
        (4, SQUARE, 0.7, 1.1),
        (4, SQUARE, 0, 0.9),
        (3, [(1, 2)], 1.3, 0.5),
        (6, TWO_TRIANGLES, 3, 0.21),
    ],
)
def test_cost_layer_applies_the_classical_cost_as_phases(n, edges, weight, gamma):
    # The rzz gates must give every basis state x the phase exp(-i * gamma * cost(x)),
    # up to a global phase. This ties the circuit to partition_cost.
    qc = QuantumCircuit(n)
    add_cost_layer(qc, n, edges, weight, gamma)
    target = np.diag(np.exp(-1j * gamma * np.array(partition_diagonal(n, edges, weight))))
    assert Operator(qc).equiv(Operator(target))


@pytest.mark.parametrize("layers", [1, 2, 3])
@pytest.mark.parametrize("n, edges", [(4, SQUARE), (6, TWO_TRIANGLES)])
def test_each_layer_adds_one_gate_per_pair(n, edges, layers):
    qc = partition_circuit(n, edges, 2, [0.1] * layers, [0.2] * layers)
    assert qc.num_nonlocal_gates() == layers * n * (n - 1) // 2


def test_unequal_parameter_lists_are_rejected():
    with pytest.raises(ValueError):
        partition_circuit(4, SQUARE, 2, [0.1, 0.2], [0.3])


@pytest.mark.parametrize("n, edges", [(4, SQUARE), (6, TWO_TRIANGLES)])
@pytest.mark.parametrize("weight", [0.5, 2, 5])
def test_start_state_scores_the_mean_cost(n, edges, weight):
    expected = len(edges) / 2 + weight * n / 4
    assert expected_cost(n, edges, weight, [0.0], [0.0]) == pytest.approx(expected, abs=1e-12)


def test_expected_cost_reference_value():
    # With gamma = 0 the repeated-layer bug was invisible; this value exposed it.
    assert expected_cost(4, SQUARE, 2, [0.4], [0.3]) == pytest.approx(6.098205537571477, abs=1e-9)


@pytest.mark.parametrize("gamma, beta", ANGLES)
def test_without_penalty_the_circuit_is_the_maxcut_circuit(gamma, beta):
    assert expected_cost(4, SQUARE, 0, [gamma], [beta]) == pytest.approx(
        expected_cut(4, SQUARE, [gamma], [beta]), abs=1e-12
    )


def test_expected_cost_never_goes_below_the_brute_force_minimum():
    best, _ = min_partition_cost(4, SQUARE, 2)
    rng = np.random.default_rng(0)
    for _ in range(50):
        gammas = rng.uniform(-pi, pi, 2)
        betas = rng.uniform(-pi, pi, 2)
        assert expected_cost(4, SQUARE, 2, gammas, betas) >= best - 1e-12


def test_two_layers_reach_the_optimum_exactly():
    # Angles found by optimize_partition, rounded to the multiples of pi they converge to.
    gammas, betas = [3 * pi / 2, pi / 2], [-pi / 8, 5 * pi / 8]
    assert expected_cost(4, SQUARE, 2, gammas, betas) == pytest.approx(3.0, abs=1e-9)
    probs = Statevector(partition_circuit(4, SQUARE, 2, gammas, betas)).probabilities_dict()
    _, best_all = balanced_min_cut(4, SQUARE)
    assert feasible_probability(probs, 4) == pytest.approx(1.0, abs=1e-9)
    assert optimal_probability(probs, best_all) == pytest.approx(1.0, abs=1e-9)


def test_optimizer_finds_single_layer_optimum():
    best_f, (gammas, betas) = optimize_partition(4, SQUARE, 2, 1)
    assert best_f == pytest.approx(3.5728, abs=1e-3)
    assert len(gammas) == 1 and len(betas) == 1


def test_optimizer_keeps_weight_and_layers_apart():
    # Weight 0.5 with one layer: the weight must not be used as the number of layers.
    best_f, (gammas, betas) = optimize_partition(4, SQUARE, 0.5, 1, n_starts=3, seed=1)
    assert len(gammas) == 1 and len(betas) == 1
    assert best_f >= min_partition_cost(4, SQUARE, 0.5)[0] - 1e-9


def test_optimizer_is_reproducible_with_a_seed():
    first = optimize_partition(4, SQUARE, 2, 1, n_starts=3, seed=1)
    second = optimize_partition(4, SQUARE, 2, 1, n_starts=3, seed=1)
    assert first == second


@pytest.mark.parametrize("n, edges", [(4, SQUARE), (6, TWO_TRIANGLES)])
def test_feasible_probability_of_the_start_state(n, edges):
    # All bitstrings are equally likely, so the answer is a count: C(n, n/2) / 2^n.
    probs = Statevector(partition_circuit(n, edges, 2, [0.0], [0.0])).probabilities_dict()
    assert feasible_probability(probs, n) == pytest.approx(comb(n, n // 2) / 2**n, abs=1e-12)


def test_optimal_probability_converts_to_qiskit_order():
    # Optimal bitstrings with vertex 1 on the left: 110010 and 001101.
    # Qiskit writes them reversed: 010011 and 101100.
    # 110010 is also a key here, so forgetting the reversal gives 0.1 instead of 0.9.
    best_all = ["110010", "001101"]
    probs = {"010011": 0.6, "101100": 0.3, "110010": 0.1}
    assert optimal_probability(probs, best_all) == pytest.approx(0.9)


def test_optimal_probability_counts_missing_keys_as_zero():
    assert optimal_probability({"0011": 0.25}, ["1100", "0110"]) == pytest.approx(0.25)
