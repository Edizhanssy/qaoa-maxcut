![tests](https://github.com/Edizhanssy/qaoa-maxcut/actions/workflows/tests.yml/badge.svg)

# QAOA for MaxCut, built from the graph up

A small learning project: QAOA for the MaxCut problem, with the circuit built gate by gate from the edge list in Qiskit and every result checked against a brute-force reference.

**Status:** the core is done. QAOA with p = 1, 2, 3 layers, a multi-start optimizer loop, and a transpilation comparison, all on a 4-vertex test graph. A pytest suite of 35 tests runs on every push and pull request through GitHub Actions.

## What is in the repository

| File | Contents |
|---|---|
| `maxcut_bruteforce.py` | `cut_value`, `brute_force`, `cost_diagonal`: the classical reference |
| `circuit_qiskit.py` | `qaoa_circuit`, `expected_cut`, `optimize_qaoa` and the four experiments below |
| `tests/` | pytest suite: 13 tests for the classical reference, 22 for the circuit, the optimizer and the transpilation |
| `.github/workflows/tests.yml` | CI: installs `requirements.txt` and runs the tests on every push and pull request |
| `requirements.txt` | pinned package versions |

## Conventions

- Vertices are numbered from 1. Vertex `i` is qubit `i - 1`.
- `brute_force` returns bitstrings with vertex 1 as the **leftmost** character.
- `cost_diagonal` lists the cut values in Qiskit's basis-state order, where qubit 0 (vertex 1) is the **rightmost** bit.
- Cost layer: $e^{-i\gamma H_C}$ with $H_C = \sum_{(i,j) \in E} \frac{1 - Z_i Z_j}{2}$, implemented as `rzz(-gamma)` on every edge (the constant term is a global phase).
- Mixer: $e^{-i\beta X}$ on every qubit, implemented as `rx(2 * beta)`.
- Score: $F = \sum_x P(x)\, C(x)$, computed as the dot product of the circuit's probabilities with `cost_diagonal`.

## Results

Test graph: 4 vertices, edges 12, 23, 34, 41, 13 (a square with one diagonal). The brute-force optimum is 4, reached by `0101` and `1010`. The starting state (all qubits in the plus state) gives F = 2.5, which is (number of edges) / 2.

| Layers p | Best F | Approximation ratio | Probability of an optimal bitstring | Depth | Two-qubit gates |
|---|---|---|---|---|---|
| 1 | 3.2371 | 0.809 | 0.328 | 7 | 5 |
| 2 | 3.8558 | 0.964 | 0.863 | 13 | 10 |
| 3 | 3.9957 | 0.999 | 0.996 | 19 | 15 |

"Best F" is the best of 20 random starts of the optimizer (COBYLA, seed 0), not a proven global optimum. Depth and gate counts refer to the circuit before transpilation.

### Experiment A: circuit against the closed-form result

For a single edge the p = 1 score can be derived by hand. After the cost layer and the mixer, the amplitude of `01` is $\frac{1}{2}\left(\cos 2\beta\, e^{-i\gamma} - i \sin 2\beta\right)$, which gives

$$F(\gamma, \beta) = \frac{1 + \sin(4\beta)\,\sin(\gamma)}{2}$$

The circuit was compared with this formula on a 13 x 13 grid of angles, for two graphs: the single edge (2 qubits) and the single edge plus one idle vertex (3 qubits). All 338 comparisons pass with a tolerance of 1e-12; the largest difference is 1.1e-15.

### Experiment B: grid scan for p = 1

A 50 x 50 grid over gamma in [0, pi] and beta in [0, pi/2] gives F = 3.236 at gamma = 0.577, beta = 0.321. A single layer does not reach the optimum of 4, but it moves probability from poor bitstrings to good ones: cut values 0 and 2 drop to about 0.01 each, the two optimal bitstrings rise from 0.0625 to about 0.166 each. With a total probability of 0.33, ten shots contain at least one optimal sample with a chance of about 0.98. The answer of the algorithm is therefore the best sample, not F itself.

### Experiment C: transpilation

The best p = 1 circuit, transpiled to the basis `cx, rz, sx, x` (Qiskit 2.6.2, `optimization_level=1`, `seed_transpiler=1`):

| Target | Depth | Two-qubit gates |
|---|---|---|
| Original circuit (`h`, `rzz`, `rx`) | 7 | 5 |
| Basis gates, all-to-all connectivity | 23 | 10 |
| Basis gates, ring 0-1-2-3-0 | 26 | 13 |
| Basis gates, line 0-1-2-3 | 39 | 19 |

Each `rzz` becomes two `cx`. The extra cost follows how well the graph fits the hardware: on the ring one edge has no neighbouring qubits (one SWAP, three more `cx`), on the line two edges do not (three SWAPs, nine more `cx`). Both transpiled circuits were checked to be equivalent to the original with `Operator.from_circuit(...).equiv(...)`.

### Experiment D: more layers and an optimizer

A grid scan needs 50^(2p) evaluations, which is 2,500 for p = 1 and more than six million for p = 2. `optimize_qaoa` replaces it with a classical optimizer (COBYLA from SciPy) started from 20 random points. The results are in the table at the top of this section: the approximation ratio rises from 0.81 to 0.999 over three layers, and each layer costs five more two-qubit gates.

## Expected, observed, reason

**1. The idle-vertex test.**

- Expected: adding a vertex with no edges does not change the score, so F = 1 at gamma = pi/2, beta = pi/8.
- Observed: F = 0.5.
- Reason: Qiskit writes bitstrings right to left (qubit 0 is the rightmost character), while my cost table was built left to right. Each probability was multiplied with the cut value of the reversed bitstring.
- How it was found: the two-qubit test passed because reversing a two-character string only swaps the two endpoints of the edge. The idle vertex breaks that symmetry. Printing the probabilities per bitstring showed that the two correlated positions were the last two characters, not the first two.
- Fix: `cost_diagonal` now builds its list in Qiskit's order.

**2. The ring that was deeper than the line.**

- Expected: a ring is better connected than a line, so the transpiled circuit should be shallower.
- Observed: 13 two-qubit gates as predicted, but depth 53 against 39 for the line, and more single-qubit gates (35 `rz` and 20 `sx` instead of 25 and 12).
- Reason: I had written the ring's coupling map with each pair in one direction only. Every `cx` needed in the other direction was flipped with extra Hadamards.
- Fix: listing each pair in both directions gives depth 26, with the single-qubit counts back at 25 and 12.

**3. The optimizer that stopped early.**

- Expected: starting the p = 2 optimization from the p = 1 optimum finds the best two-layer result.
- Observed: F = 3.457 (ratio 0.864), reported as converged.
- Reason: a local optimum. From 20 random starts the same optimizer ends at several different values between 3.22 and 3.86.
- Fix: multi-start, keeping the best result: F = 3.856 (ratio 0.964).

**4. The first CI run was red.**

- Expected: the tests pass on my machine, so they pass in CI.
- Observed: `ImportError: cannot import name 'optimize_qaoa'` in the CI log.
- Reason: I had pushed the new tests but not the code they test. CI only sees what is in the repository, not what is on my disk.
- Fix: committing and pushing `circuit_qiskit.py`; the next run was green.
- Also learned: a workflow file outside `.github/workflows/` is silently ignored. My first push had it one folder too high, so nothing ran at all.

## How to run

```
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python maxcut_bruteforce.py
python circuit_qiskit.py
```

Developed with Qiskit 2.6.2, which needs Python 3.10 or newer. `circuit_qiskit.py` takes about a minute, almost all of it in the 60 optimizer runs of Experiment D.

To run the tests:

```
python -m pip install pytest
python -m pytest
```

The 35 tests take a few seconds. CI runs the same two commands on Python 3.12.

## Next steps

1. Estimating F from a finite number of shots instead of exact probabilities.
2. Experiment C for p = 2 and p = 3.
3. A constrained problem: balanced graph partitioning as a QUBO with a penalty term.
4. A classical baseline with my own tensor-network contraction code.

## AI assistance

I worked through this project step by step with an AI assistant (Claude) in a question-and-answer format: it explained the concepts and asked questions, and I wrote and debugged the functions (`cut_value`, `brute_force`, `cost_diagonal`, `qaoa_circuit`, `expected_cut`, `optimize_qaoa`) and the ring variation of Experiment C. Three experiment blocks were written by the assistant and run by me: the formula sweep in Experiment A, the grid scan in Experiment B and the line comparison in Experiment C. The test suite in `tests/` and the CI workflow were written by the assistant; I ran them and fixed the two problems of the first runs (the workflow file in the wrong folder and code that was not pushed). This README was drafted by the assistant from my results.