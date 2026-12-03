# QAOA for MaxCut, built from the graph up

A small learning project: QAOA for the MaxCut problem, with the circuit built gate by gate from the edge list in Qiskit and every result checked against a brute-force reference.

**Status:** work in progress. Single-layer QAOA (p = 1) is done and validated; the optimizer loop and deeper circuits are next.

## What is in the repository

| File | Contents |
|---|---|
| `maxcut_bruteforce.py` | `cut_value`, `brute_force`, `cost_diagonal`: the classical reference |
| `circuit_qiskit.py` | `qaoa_circuit`, `expected_cut` and the three experiments below |

## Conventions

- Vertices are numbered from 1. Vertex `i` is qubit `i - 1`.
- `brute_force` returns bitstrings with vertex 1 as the **leftmost** character.
- `cost_diagonal` lists the cut values in Qiskit's basis-state order, where qubit 0 (vertex 1) is the **rightmost** bit.
- Cost layer: $e^{-i\gamma H_C}$ with $H_C = \sum_{(i,j) \in E} \frac{1 - Z_i Z_j}{2}$, implemented as `rzz(-gamma)` on every edge (the constant term is a global phase).
- Mixer: $e^{-i\beta X}$ on every qubit, implemented as `rx(2 * beta)`.
- Score: $F = \sum_x P(x)\, C(x)$, computed as the dot product of the circuit's probabilities with `cost_diagonal`.

## Results so far

Test graph: 4 vertices, edges 12, 23, 34, 41, 13 (a square with one diagonal).

| Quantity | Value |
|---|---|
| Brute-force optimum | 4, reached by `0101` and `1010` |
| Starting state (all qubits in the plus state) | F = 2.5, which is (number of edges) / 2 |
| Best p = 1 score on a 50 x 50 grid | F = 3.236 at gamma = 0.577, beta = 0.321 |
| Approximation ratio | 0.809 |
| Probability of the two optimal bitstrings | 0.125 at the start, about 0.33 at the best point |
| Chance of at least one optimal sample in 10 shots | about 0.98 |

### Experiment A: circuit against the closed-form result

For a single edge the p = 1 score can be derived by hand. After the cost layer and the mixer, the amplitude of `01` is $\frac{1}{2}\left(\cos 2\beta\, e^{-i\gamma} - i \sin 2\beta\right)$, which gives

$$F(\gamma, \beta) = \frac{1 + \sin(4\beta)\,\sin(\gamma)}{2}$$

The circuit was compared with this formula on a 13 x 13 grid of angles, for two graphs: the single edge (2 qubits) and the single edge plus one idle vertex (3 qubits). All 338 comparisons pass with a tolerance of 1e-12; the largest difference is 1.1e-15.

### Experiment B: the 4-vertex graph

A grid scan over gamma in [0, pi] and beta in [0, pi/2] gives the numbers in the table above. A single QAOA layer does not reach the optimum of 4, but it moves probability from poor bitstrings to good ones: cut values 0 and 2 drop to about 0.01 each, the two optimal bitstrings rise to about 0.166 each. The answer of the algorithm is therefore the best sample, not F itself.

### Experiment C: transpilation

The best p = 1 circuit, transpiled to the basis `cx, rz, sx, x` (Qiskit 2.6.2, `optimization_level=1`, `seed_transpiler=1`):

| Target | Depth | Two-qubit gates |
|---|---|---|
| Original circuit (`h`, `rzz`, `rx`) | 7 | 5 |
| Basis gates, all-to-all connectivity | 23 | 10 |
| Basis gates, line 0-1-2-3 | 39 | 19 |

Each `rzz` becomes two `cx`. On the line, three SWAPs (nine more `cx`) are needed, because a line of four qubits has three neighbouring pairs and the graph has five edges. The transpiled circuit was checked to be equivalent to the original with `Operator.from_circuit(...).equiv(...)`.

Still to do: the same comparison for a ring-shaped coupling map.

## Expected, observed, reason

**The idle-vertex test.**

- Expected: adding a vertex with no edges does not change the score, so F = 1 at gamma = pi/2, beta = pi/8.
- Observed: F = 0.5.
- Reason: Qiskit writes bitstrings right to left (qubit 0 is the rightmost character), while my cost table was built left to right. Each probability was multiplied with the cut value of the reversed bitstring.
- How it was found: the two-qubit test passed because reversing a two-character string only swaps the two endpoints of the edge. The idle vertex breaks that symmetry. Printing the probabilities per bitstring showed that the two correlated positions were the last two characters, not the first two.
- Fix: `cost_diagonal` now builds its list in Qiskit's order.

## How to run

```
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install qiskit
python maxcut_bruteforce.py
python circuit_qiskit.py
```

Developed with Qiskit 2.6.2, which needs Python 3.10 or newer.

## Next steps

1. Ring-shaped coupling map in Experiment C.
2. `qaoa_circuit` with several layers (lists of gammas and betas).
3. A classical optimizer loop instead of the grid scan.
4. Approximation ratio and success probability for p = 1, 2, 3.
5. Tests in a separate file and CI.

## AI assistance

I worked through this project step by step with an AI assistant (Claude) in a question-and-answer format: it explained the concepts and asked questions, and I wrote and debugged the core functions (`cut_value`, `brute_force`, `cost_diagonal`, `qaoa_circuit`, `expected_cut`). Three experiment blocks were written by the assistant and run by me: the formula sweep in Experiment A, the grid scan in Experiment B and the transpilation comparison in Experiment C. The first draft of this README was also written by the assistant from my results.