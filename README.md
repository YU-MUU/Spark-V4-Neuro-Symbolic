# Spark-V4-Neuro-Symbolic

[![Software DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24963145.svg)](https://doi.org/10.5281/zenodo.24963145)
[![Paper DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24963178.svg)](https://doi.org/10.5281/zenodo.24963178)

**Version 0.2.2** — an experimental branch of SparkAgent V4.0 in which a
connectionist layer proposes actions but never asserts facts.

Repository: <https://github.com/YU-MUU/Spark-V4-Neuro-Symbolic>

```text
symbolic first     act only when a record-backed move exists
neural proposal    only when no adjacent open gap exists
hypothesis         recorded as an R event, never as an A/N claim
write-back         the judged consequence becomes a method (source=neural)
selection          reward(predicted), never past success
```

No probability enters the record store. No threshold decides whether a claim
holds. V4's `Body/core.py` is unchanged.

## Paper

`paper/paper_v4ns.pdf` (7 pages) is included in this repository:

```text
SparkAgent V4-Neuro-Symbolic:
A Symbolic-First Seam for Neural Proposals
```

```text
Software DOI  10.5281/zenodo.24963145
Paper DOI     10.5281/zenodo.24963178
```

## Bare-metal companion

The same seam is demonstrated on bare-metal AArch64 in **SparkOS-Neuro-Symbolic
0.2.0**, attached to the v0.2.2 release:

```text
https://github.com/YU-MUU/Spark-V4-Neuro-Symbolic/releases/tag/v0.2.2
asset: SparkOS-Neuro-Symbolic-0.2.0.tar.gz
```

It runs on QEMU `virt` and `raspi3b`, carries the V4 mechanism suite
(negation/reaffirm/cycle, C/W, variables, P1/P2, identity, merges), and is
hardware-ready but not hardware-verified.

## Results

3×3 grid, 20 episodes per condition, at most 30 steps:

```text
condition          reached  steps  cells  gaps closed  contradictions
pure V4            0/20     1.0    1.0    0.0          0
NS random          13/20    23.4   6.5    5.5          0
NS imitation       20/20    9.0    5.0    4.0          0
```

Pure V4 stops when no record-backed move exists. The random proposer explores
but wanders. The imitation-warmed proposer reaches the goal in 9 steps. No
condition produces a contradiction: the neural layer never asserts anything.

## Install and run

Python 3.10+, NumPy.

```bash
python3 -m pip install numpy
python3 -m unittest discover -s tests     # 125 tests
python3 run_ns_grid.py                    # reproduce the table
make paper                                # rebuild the PDF
```

## Layout

```text
Body/core.py       V4 judgment layer, unchanged
ns/world.py        3x3 grid
ns/neural.py       linear softmax proposer
ns/agent.py        the seam: symbolic first, neural fallback
run_ns_grid.py     experiment
tests/             V4 tests (114) + seam tests (11)
paper/             LaTeX source, PDF, figures
Makefile           test / paper / clean
.github/workflows  CI: Ubuntu, Windows, macOS; Python 3.10, 3.12
```

## The seam

```text
1  adjacent cell has an open gap?   -> move, V4 closes it (+2)
2  else a positive-value learned method at this cell? -> use it
3  else neural proposer             -> hypothesis (R event)
4  V4 judges the observation        -> match / gap / negation
5  write back the judged consequence:
       +2 -> resolution, -1 -> contradiction, 0 -> no predicted event
6  method used without +2 -> method_retired; never selected again
```

The write-back stores consequences, not probabilities. A method is worth what
its predicted event is worth; ranking by recent success would be statistical
induction, and is deliberately not implemented.

## Limits

```text
1  toy 3x3 grid, one goal, perfect observability
2  linear proposer; imitation labels come from BFS
3  the neural layer's blind spots are invisible to V4
4  a neutral method is recorded but never selected
5  no claim about general intelligence or real perception
```

## License

AGPL-3.0-or-later. See `LICENSE`.

## AI disclosure

Architecture, rules and the decision to keep probability out of judgment: the
human author. Implementation, tests, figures, CI and draft: written with
DeepSeek Harness as a programmer under the author's direction. The AI is not an
author and makes no scientific claim; every claim and every error is the human
author's.
