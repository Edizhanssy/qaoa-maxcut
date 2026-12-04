from itertools import product

import pytest

from maxcut_bruteforce import brute_force, cost_diagonal, cut_value

SQUARE = [(1, 2), (2, 3), (3, 4), (4, 1), (1, 3)]
TRIANGLE = [(1, 2), (1, 3), (2, 3)]


@pytest.mark.parametrize(
    "bitstring, expected",
    [("0000", 0), ("0001", 2), ("0010", 3), ("0101", 4)],
)
def test_cut_value_matches_hand_results(bitstring, expected):
    assert cut_value(bitstring, SQUARE) == expected


def test_cut_value_reproduces_triangle_table():
    values = [cut_value(format(k, "03b"), TRIANGLE) for k in range(8)]
    assert values == [0, 2, 2, 2, 2, 2, 2, 0]


@pytest.mark.parametrize("n, edges", [(3, TRIANGLE), (4, SQUARE)])
def test_flipping_all_bits_keeps_the_cut(n, edges):
    for bits in product("01", repeat=n):
        x = "".join(bits)
        flipped = "".join("1" if b == "0" else "0" for b in x)
        assert cut_value(x, edges) == cut_value(flipped, edges)


def test_brute_force_square():
    assert brute_force(4, SQUARE) == (4, ["0101", "1010"])


def test_brute_force_triangle():
    assert brute_force(3, TRIANGLE) == (2, ["001", "010", "011", "100", "101", "110"])


def test_brute_force_graph_without_edges():
    assert brute_force(2, []) == (0, ["00", "01", "10", "11"])


def test_cost_diagonal_is_in_qiskit_order():
    # One edge between vertex 1 and vertex 2, vertex 3 idle.
    # In Qiskit's order the two rightmost bits belong to vertices 1 and 2.
    assert cost_diagonal(3, [(1, 2)]) == [0, 1, 1, 0, 0, 1, 1, 0]


@pytest.mark.parametrize("n, edges", [(3, TRIANGLE), (4, SQUARE)])
def test_cost_diagonal_mean_is_half_the_edges(n, edges):
    diagonal = cost_diagonal(n, edges)
    assert sum(diagonal) / len(diagonal) == len(edges) / 2
