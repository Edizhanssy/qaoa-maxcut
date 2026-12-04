import pytest

from graph_partition import (
    balanced_min_cut,
    min_partition_cost,
    partition_cost,
    partition_diagonal,
    penalty,
)
from maxcut_bruteforce import cut_value

SQUARE = [(1, 2), (2, 3), (3, 4), (4, 1), (1, 3)]
PLAIN_SQUARE = [(1, 2), (2, 3), (3, 4), (4, 1)]
TWO_PIECES = [(1, 3), (2, 4)]
TWO_TRIANGLES = [(1, 2), (2, 3), (1, 3), (4, 5), (5, 6), (4, 6), (3, 4)]

GRAPHS = [(2, [(1, 2)]), (4, SQUARE), (4, PLAIN_SQUARE), (4, TWO_PIECES), (6, TWO_TRIANGLES)]


def complement(x):
    return "".join("1" if b == "0" else "0" for b in x)


def test_balanced_min_cut_matches_hand_result():
    assert balanced_min_cut(4, SQUARE) == (3, ["0011", "0110", "1001", "1100"])


def test_balanced_min_cut_drops_earlier_worse_bitstrings():
    # The first balanced bitstring (0011) has cut 2 here, the minimum is 0.
    # This is the test that exposed the list that was never reset.
    assert balanced_min_cut(4, TWO_PIECES) == (0, ["0101", "1010"])


def test_balanced_min_cut_plain_square():
    assert balanced_min_cut(4, PLAIN_SQUARE) == (2, ["0011", "0110", "1001", "1100"])


def test_balanced_min_cut_single_edge():
    assert balanced_min_cut(2, [(1, 2)]) == (1, ["01", "10"])


def test_balanced_min_cut_two_triangles_cuts_only_the_bridge():
    assert balanced_min_cut(6, TWO_TRIANGLES) == (1, ["000111", "111000"])


@pytest.mark.parametrize("n, edges", GRAPHS)
def test_balanced_min_cut_returns_balanced_bitstrings_with_that_cut(n, edges):
    best, best_all = balanced_min_cut(n, edges)
    assert best_all
    for x in best_all:
        assert x.count("1") == n // 2
        assert cut_value(x, edges) == best
        assert complement(x) in best_all


@pytest.mark.parametrize(
    "bitstring, expected",
    [("0011", 0), ("1000", 1), ("0111", 1), ("1111", 4), ("0000", 4), ("01", 0), ("111000", 0), ("111111", 9)],
)
def test_penalty_matches_hand_results(bitstring, expected):
    assert penalty(bitstring) == expected


@pytest.mark.parametrize("bitstring", ["0011", "1000", "0000", "010011"])
def test_penalty_is_the_same_for_the_complement(bitstring):
    assert penalty(bitstring) == penalty(complement(bitstring))


@pytest.mark.parametrize(
    "bitstring, expected",
    [("0011", 3), ("1000", 5), ("0000", 8), ("0101", 4), ("0100", 4)],
)
def test_partition_cost_matches_hand_results(bitstring, expected):
    assert partition_cost(bitstring, SQUARE, 2) == expected


def test_partition_cost_without_penalty_is_the_cut():
    for k in range(16):
        x = format(k, "04b")
        assert partition_cost(x, SQUARE, 0) == cut_value(x, SQUARE)


@pytest.mark.parametrize("n, edges", GRAPHS)
def test_large_enough_weight_reproduces_the_constrained_optimum(n, edges):
    assert min_partition_cost(n, edges, 2) == balanced_min_cut(n, edges)


def test_weight_below_the_threshold_lets_an_infeasible_bitstring_win():
    # 0000 costs 0 + 0.5 * 4 = 2, which beats the balanced minimum of 3.
    assert min_partition_cost(4, SQUARE, 0.5) == (2.0, ["0000", "1111"])


def test_weight_at_the_threshold_gives_a_tie():
    # 0100 costs 2 + 1 = 3, the same as the balanced minimum.
    best, best_all = min_partition_cost(4, SQUARE, 1)
    assert best == 3
    assert "0011" in best_all and "0100" in best_all
    assert len(best_all) == 8


def test_partition_diagonal_matches_reference_list():
    expected = [8, 5, 4, 3, 5, 4, 3, 4, 4, 3, 4, 5, 3, 4, 5, 8]
    assert partition_diagonal(4, SQUARE, 2) == expected


def test_partition_diagonal_is_in_qiskit_order():
    # Index 1 is the basis state with only qubit 0 set, i.e. vertex 1 alone.
    # Vertex 1 alone costs 5, vertex 4 alone costs 4, so the two orders differ.
    diagonal = partition_diagonal(4, SQUARE, 2)
    assert diagonal[1] == partition_cost("1000", SQUARE, 2) == 5
    assert diagonal[8] == partition_cost("0001", SQUARE, 2) == 4


@pytest.mark.parametrize("n, edges", GRAPHS)
@pytest.mark.parametrize("weight", [0, 0.5, 2, 5])
def test_partition_diagonal_mean(n, edges, weight):
    # Uniform average: half the edges are cut, and the mean penalty is n / 4.
    diagonal = partition_diagonal(n, edges, weight)
    assert sum(diagonal) / len(diagonal) == pytest.approx(len(edges) / 2 + weight * n / 4)


@pytest.mark.parametrize("n, edges", GRAPHS)
def test_partition_diagonal_minimum_is_the_brute_force_minimum(n, edges):
    best, _ = min_partition_cost(n, edges, 2)
    assert min(partition_diagonal(n, edges, 2)) == best
