![tests](https://github.com/Edizhanssy/qaoa-maxcut/actions/workflows/tests.yml/badge.svg)

# QAOA for MaxCut, built from the graph up

A small learning project in two parts. Part one is QAOA for the MaxCut problem, with the circuit built gate by gate from the edge list in Qiskit and every result checked against a brute-force reference. Part two adds a constraint: balanced graph partitioning, written as a QUBO with a penalty term and solved with the same machinery.

**Status:** both parts are done. MaxCut: QAOA with p = 1, 2, 3 layers, a multi-start optimizer loop, and a transpilation comparison on a 4-vertex test graph. Partitioning: the penalty formulation, its circuit, and four experiments on a 4-vertex and a 6-vertex graph. A pytest suite of 139 tests runs on every push and pull request through GitHub Actions.

## What is in the repository

| File | Contents |
|---|---|
| `maxcut_bruteforce.py` | `cut_value`, `brute_force`, `cost_diagonal`: the classical reference |
| `circuit_qiskit.py` | `qaoa_circuit`, `expected_cut`, `optimize_qaoa` and Experiments A to D |
| `graph_partition.py` | `balanced_min_cut`, `penalty`, `partition_cost`, `min_partition_cost`, `partition_diagonal`: the classical reference for partitioning |
| `partition_qiskit.py` | `add_cost_layer`, `partition_circuit`, `expected_cost`, `optimize_partition`, `feasible_probability`, `optimal_probability` and Experiments E to H |
| `tests/` | pytest suite, 139 tests: 13 and 22 for the two MaxCut files, 62 and 42 for the two partitioning files |
| `.github/workflows/tests.yml` | CI: installs `requirements.txt` and runs the tests on every push and pull request |
| `requirements.txt` | pinned package versions |

## Conventions

- Vertices are numbered from 1. Vertex `i` is qubit `i - 1`.
- `brute_force` returns bitstrings with vertex 1 as the **leftmost** character.
- `cost_diagonal` lists the cut values in Qiskit's basis-state order, where qubit 0 (vertex 1) is the **rightmost** bit.
- Cost layer: $e^{-i\gamma H_C}$ with $H_C = \sum_{(i,j) \in E} \frac{1 - Z_i Z_j}{2}$, implemented as `rzz(-gamma)` on every edge (the constant term is a global phase).
- Mixer: $e^{-i\beta X}$ on every qubit, implemented as `rx(2 * beta)`.
- Score: $F = \sum_x P(x)\, C(x)$, computed as the dot product of the circuit's probabilities with `cost_diagonal`.
- Partitioning: bit $x_i$ is the part (MPI rank) of vertex `i`. A bitstring is *feasible* if it has exactly n/2 ones. `balanced_min_cut` and `min_partition_cost` return bitstrings with vertex 1 on the left, `partition_diagonal` is in Qiskit's order.
- In the partitioning code `P` is the weight of the penalty and `layers` the number of layers. In the formulas of part one, $P(x)$ is a probability.

## MaxCut results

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

## Balanced graph partitioning

### The problem

Splitting a mesh over two MPI ranks is a graph problem. Every vertex goes to rank 0 or rank 1 (one bit per vertex), every edge between the two ranks is communication, and both ranks should get the same number of vertices. The cut is therefore *minimised* now, under the constraint $\sum_i x_i = n/2$. Without the constraint the answer is useless: `0000` has cut 0 because everything sits on one rank.

Real meshes are partitioned with tools such as METIS, and nobody would use QAOA for that. I chose the problem because it is the smallest example of a constraint, and one I can explain from my own HPC work.

### From the constraint to a penalty

QAOA cannot forbid bitstrings, so the constraint goes into the cost. With $d(x) = \sum_i x_i - n/2$ the cost is

$$f(x) = C(x) + P\, d(x)^2$$

The square makes too few and too many ones equally expensive; $d$ itself would reward `0000`. In spin variables, $x_i = (1 - z_i)/2$, the penalty becomes

$$d^2 = \frac{n}{4} + \frac{1}{2}\sum_{i<j} z_i z_j$$

The sum runs over **all** pairs of vertices, not only over the edges: the penalty couples every qubit with every other one. Together with the cut term, each pair gets one `rzz` in the cost layer:

| Pair | Coefficient of $z_i z_j$ | Gate |
|---|---|---|
| Edge | $(P - 1)/2$ | `rzz(gamma * (P - 1))` |
| No edge | $P/2$ | `rzz(gamma * P)` |

For $P = 0$ this is the MaxCut circuit again. That these gates implement $f$ is not taken on trust: a test compares the cost layer with the diagonal matrix of the phases $e^{-i\gamma f(x)}$ using `Operator.equiv`, for five combinations of graph, weight and angle.

### How large must P be?

On the 4-vertex graph the best feasible bitstrings (`0011`, `0110`, `1001`, `1100`) have cut 3. Moving one vertex to the other rank can lower the cut to 2 (`0100`) at a penalty of $P$, so the infeasible bitstring loses only if $2 + P > 3$, that is $P > 1$. Brute force over all 16 bitstrings confirms the threshold:

| P | Lowest cost | Reached by |
|---|---|---|
| 0.5 | 2 | `0000`, `1111` (infeasible) |
| 1 | 3 | the four feasible optima and four infeasible bitstrings, tied |
| 2 | 3 | exactly the four feasible optima |

### Test graphs and what is measured

- 4 vertices: the square with one diagonal from part one. Balanced minimum cut 3, reached by 4 of 16 bitstrings.
- 6 vertices: two triangles joined by one edge (3-4). Balanced minimum cut 1 (cut only the bridge), reached by 2 of 64 bitstrings, `000111` and `111000`.

Two probabilities are reported. P(feasible) is the probability that a sample satisfies the constraint, P(optimal) the probability that it is one of the best feasible bitstrings. All optimizer results are the best of 20 random starts (COBYLA, seed 0), not proven optima.

The numbers below are from my machine (macOS, Python 3.14). The same code and seed on Linux gave the same values to four digits, except for the rows with P = 5 and P = 20 in Experiment F and the warm start in Experiment H, which differ slightly (for example F = 4.4187 instead of 4.3986 for P = 20).

### Experiment E: layers on 4 vertices (P = 2)

| Layers | F | P(feasible) | P(optimal) | Depth | Two-qubit gates |
|---|---|---|---|---|---|
| 1 | 3.5728 | 0.7281 | 0.5507 | 7 | 6 |
| 2 | 3.0000 | 1.0000 | 1.0000 | 12 | 12 |
| 3 | 3.0000 | 1.0000 | 1.0000 | 17 | 18 |

Two layers solve this instance exactly. F equals the brute-force minimum of 3, and since no bitstring costs less than 3, all probability must sit on the four optimal bitstrings. A test checks this at fixed angles (gammas 3pi/2 and pi/2, betas -pi/8 and 5pi/8), where F = 3 and P(optimal) = 1 up to rounding.

### Experiment F: the penalty weight (2 layers)

| Graph | P | F | P(feasible) | P(optimal) |
|---|---|---|---|---|
| 4 vertices | 0.5 | 2.0775 | 0.0223 | 0.0220 |
| 4 vertices | 1 | 3.0000 | 0.5000 | 0.5000 |
| 4 vertices | 2 | 3.0000 | 1.0000 | 1.0000 |
| 6 vertices | 0.5 | 1.4476 | 0.8793 | 0.8451 |
| 6 vertices | 2 | 1.8271 | 0.8863 | 0.8347 |
| 6 vertices | 5 | 3.3149 | 0.9235 | 0.5499 |
| 6 vertices | 20 | 4.3986 | 0.9714 | 0.4537 |

- Below the threshold (4 vertices, P = 0.5) the algorithm works well and solves the wrong problem: F = 2.08 is close to the unconstrained minimum of 2, and 98 % of the probability is on infeasible bitstrings.
- At the threshold (P = 1) the probability is split evenly between the feasible optima and the infeasible bitstrings tied with them.
- Far above the threshold (6 vertices, where it is 1/9) the constraint is satisfied more often and the problem is solved less often: from P = 0.5 to P = 20, P(feasible) rises from 0.88 to 0.97 while P(optimal) falls from 0.85 to 0.45.

The weight has to be above the threshold, but not far above it.

### Experiment G: what the penalty costs in gates

One layer of each circuit, transpiled with the settings of Experiment C. Each cell is depth / two-qubit gates.

| Circuit | Original | All-to-all | Ring | Line |
|---|---|---|---|---|
| 4 vertices, MaxCut | 7 / 5 | 23 / 10 | 26 / 13 | 39 / 19 |
| 4 vertices, partitioning | 7 / 6 | 23 / 12 | 31 / 18 | 42 / 21 |
| 6 vertices, MaxCut | 6 / 7 | 20 / 14 | 28 / 20 | 28 / 20 |
| 6 vertices, partitioning | 11 / 15 | 35 / 30 | 64 / 55 | 72 / 57 |

The cost layer has one gate per pair, n(n-1)/2, instead of one per edge: 6 instead of 5 on 4 vertices, 15 instead of 7 on 6 vertices. On a line of 6 qubits this becomes 57 two-qubit gates against 20. The penalty turns a sparse problem into a fully connected one, and limited connectivity makes that expensive. All twelve transpiled circuits were checked to be equivalent to their originals.

### Experiment H: layers on 6 vertices (P = 2)

| Layers | Start | F | P(feasible) | P(optimal) | Depth | Two-qubit gates |
|---|---|---|---|---|---|---|
| 1 | 20 random | 4.3729 | 0.5382 | 0.2914 | 11 | 15 |
| 2 | 20 random | 1.8271 | 0.8863 | 0.8347 | 18 | 30 |
| 3 | 20 random | 2.3189 | 0.9233 | 0.7081 | 25 | 45 |
| 3 | warm start | 1.6768 | 0.9042 | 0.8715 | 25 | 45 |

With two layers a sample is one of the 2 optimal bitstrings out of 64 with probability 0.83; in the starting state it is 0.03. The third row is worse than the second, which cannot be a property of the circuit (record 9).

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

**5. The list that was never reset.**

- Expected: `balanced_min_cut(4, [(1, 3), (2, 4)])` returns `(0, ['0101', '1010'])`.
- Observed: `(0, ['0011', '0101', '1010'])`, although `0011` has cut 2.
- Reason: to get rid of a duplicate entry I had commented out the line that restarts the list when a better cut is found.
- Why it stayed hidden: on the project graph the first balanced bitstring is already optimal, so the list never needed a restart and the result was right by accident.
- Fix: restart the list on a strictly better cut, append on a tie (`elif`).

**6. Thirty gates instead of six.**

- Expected: F = 6.0982 at gamma = 0.4, beta = 0.3 (4 vertices, P = 2).
- Observed: F = 5.0329, and `count_ops()` showed 30 `rzz` gates in one layer.
- Reason: a loop over the edges, left over from the MaxCut circuit, called the cost-layer function once per edge. The whole layer was applied five times.
- Why it stayed hidden: the first check, F(0, 0) = 4.5, passed, because at gamma = 0 every `rzz` is the identity no matter how often it is applied.
- Fix: one call per layer.

**7. The weight that was also the number of layers.**

- Expected: `optimize_partition` builds as many layers as I ask for, whatever the weight.
- Observed: the number of layers followed the weight (two layers for weight 2), and with weight 0.5 it failed with a `TypeError`.
- Reason: I had used `P` both for the penalty weight and for the number of layers; the two names differed only in case.
- Why it stayed hidden: with weight 2 and two layers the two numbers were equal.
- How it was found: by calling it with weight 0.5, and later with weight 2 and one layer, which raised the `ValueError` of the length check in my circuit function.
- Fix: the number of layers is now called `layers`.

**8. The reversal that no 4-vertex test can see.**

- Expected: P(optimal) = 0.83 for two layers on a 6-vertex graph whose optimal bitstrings are not mirror images of each other.
- Observed: 0.006.
- Reason: `optimal_probability` took bitstrings written with vertex 1 on the left and looked them up in Qiskit's dictionary, where vertex 1 is on the right. The same bit-order problem as record 1.
- Why it stayed hidden: reversing a balanced 4-bit string gives either the string itself or its complement, and the complement of an optimal bitstring is optimal too. On 4 vertices the wrong function returns the right number.
- Fix: reverse the bitstring before the lookup. A test with hand-made probabilities on asymmetric labels now covers it.

**9. Three layers worse than two.**

- Expected: more layers cannot give a worse F, because a third layer with zero angles reproduces the two-layer circuit.
- Observed: on 6 vertices F = 2.3189 with three layers against 1.8271 with two, each the best of 20 random starts.
- Reason: the optimizer, not the circuit. With six parameters the random starts did not find the good region.
- Fix: a warm start from the two-layer optimum plus a third layer with zero angles gives F = 1.6768 and P(optimal) = 0.87. It is a single COBYLA run, which stops after 1000 evaluations by default, so the value may not be converged.

Records 5 to 8 share a pattern with record 1: a first test passed for the wrong reason (the first candidate was already optimal, gamma was 0, the weight equalled the number of layers, 4-bit strings are mirror symmetric). Each time a second, less symmetric case exposed the bug.

## How to run

```
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python maxcut_bruteforce.py
python circuit_qiskit.py
python graph_partition.py
python partition_qiskit.py
```

Developed with Qiskit 2.6.2, which needs Python 3.10 or newer. `circuit_qiskit.py` takes about a minute, almost all of it in the 60 optimizer runs of Experiment D. `partition_qiskit.py` takes about a minute as well (67 s on my machine), most of it in the 6-vertex optimizations.

To run the tests:

```
python -m pip install pytest
python -m pytest
```

The 139 tests take a few seconds. CI runs the same two commands on Python 3.12.

## Next steps

1. Estimating F from a finite number of shots instead of exact probabilities.
2. Experiment C for p = 2 and p = 3.
3. A mixer that keeps the number of ones fixed, so that the constraint needs no penalty, compared with Experiment F.
4. Layer-by-layer warm starts as the default in the optimizer, instead of random starts only.
5. A classical baseline with my own tensor-network contraction code.

## AI assistance

I worked through this project step by step with an AI assistant (Claude) in a question-and-answer format: it explained the concepts and asked questions, and I wrote and debugged the functions (`cut_value`, `brute_force`, `cost_diagonal`, `qaoa_circuit`, `expected_cut`, `optimize_qaoa`) and the ring variation of Experiment C. Three experiment blocks were written by the assistant and run by me: the formula sweep in Experiment A, the grid scan in Experiment B and the line comparison in Experiment C. The test suite in `tests/` and the CI workflow were written by the assistant; I ran them and fixed the two problems of the first runs (the workflow file in the wrong folder and code that was not pushed).

Part two (graph partitioning) followed the same format, with more direct help. I wrote the functions in `graph_partition.py` and `partition_qiskit.py` and derived the two-vertex case of the penalty in spin variables. The assistant gave me the general spin form and the rule for the gate angles. It also ran each version of my code and reported the outputs; the failing cases in records 5 to 8 were found that way. When I was stuck it gave several fixes directly, among them the list restart in `balanced_min_cut`, the single call of the cost layer per layer, the comparison direction in `optimize_partition` and the bitstring reversal in `optimal_probability`. The block with Experiments E to H and the two test files for part two were written by the assistant and run by me.

This README was drafted by the assistant from my results.