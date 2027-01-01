# SCRWalk

**Random walks whose states are cycles of a simplicial complex**, thousands at a time, on the processor or on the GPU of a
Mac.

<p align="center"><img src="docs/images/walk.gif" width="430" alt="Two cycles wander on a complex with two holes, then tighten around the holes"></p>

A graph walk moves from vertex to vertex. Here the walker is a *cycle*, and a step pushes it across a triangle. It can wander
and split, but it can never jump over a hole. Cooled down, it tightens around the holes.

The model comes from

> T. Bonis, L. Decreusefond, V. C. Tran and Z. I. Zhang, **Random walks on simplicial complexes**,
> [arXiv:2404.08803](https://arxiv.org/abs/2404.08803) (2024).

This repository is an implementation of that walk, with several engines and a [proposed proof](docs/PROOF.md) of two
conjectures about it, one of which is stated in the article.

## Quick start

Needs a C++20 compiler (on a Mac, `xcode-select --install`) and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/cvukb/SCRWalk && cd SCRWalk
uv sync                                   # builds the C++ library and the Python package
uv run scrwalk examples/runs/torus.toml   # 1000 chains on a torus
uv run python examples/figures.py         # every figure of this page
```

```python
import scrwalk as sw

c = sw.Complex.rips(300, 0.3, holes=[(-0.5, -0.45, 0.25), (0.35, 0.4, 0.25)], seed=16)
loop = c.hole_cycles()[0]  # one cycle per hole
walk = sw.Walk(c, chains=1000, start=loop, seed=1)
walk.advance(0.25)  # exact law
walk.state  # (1000, edges) NumPy array, no copy
best, energy = c.anneal(walk.state[0], restarts=64, steps=300_000, t0=1, alpha=0.99999)
```

## What it shows

### Finding holes

![Scattered cycles, the same cycles after annealing, and the energy of 64 restarts](docs/images/annealing.png)

Vietoris–Rips complex of 300 random points with two holes (2931 edges, 12 429 triangles). Left: two cycles after the random
walk. Middle: the best of 64 parallel restarts of simulated annealing (Section 5 of the article). Right: the length during
annealing, for the cycle that starts with 223 edges. It ends with 10.

### A cycle that spreads

![One chain and the average of 2000 chains on a triangulated torus](docs/images/torus.png)

Triangulated torus (Section 4 of the article). One path is rough, the average is smooth. As the mesh shrinks, the length of the
cycle explodes but the area that it sweeps stays bounded. The article needs this bound and leaves it as Conjecture 33.
[Part A](docs/PROOF.md#part-a-the-flat-norm-stays-bounded-conjecture-33) proposes a one-page proof.

### A universal density on dense complexes

![Fraction of edges used against time and against the size of the complex](docs/images/mean_field.png)

When every triangle is present, the walk forgets its start and settles with about **38.4 %** of the edges in use. A single
nonlinear equation predicts the curves. [Part B](docs/PROOF.md#part-b-the-mean-field-equation-on-dense-complexes) proposes a proof
on every finite time interval. Why the plateau lasts so long is still a conjecture. Bars: two standard errors, 32 chains (left) and 64 (right).

### How good are the approximations?

![Errors of the exact and approximate engines](docs/images/engines.png)

Left: 200 000 chains on a 12-vertex complex, compared with the exact mean. Right: the error of tau-leaping is proportional to its
step, far above the noise between two exact engines (40 000 chains).

### Speed

![Speed of the processor and of the GPU against the number of chains](docs/images/benchmark.png)

Apple M3 Pro, full complex on 64 vertices (41 664 triangles). **The exact walk by rejection, on the processor, is the first choice
here**: about 500 million proposals and 50 to 60 million jumps per second. The GPU is slower up to 1024 chains and level at 4096. For
tau-leaping the GPU is about 14 times faster than the processor (14.4 against 1.0 billion triangle updates per second). But each step
examines every triangle, so for the same simulated time it stays more than ten times slower than exact rejection. Gillespie, on the
processor only, makes up to 3.5 million jumps per second. These speeds are orders of magnitude and change with the load of the machine.
Setup, method and full table: [docs/PERFORMANCE.md](docs/PERFORMANCE.md).

## How it works

* **Random numbers by address.** Each number is computed from (seed, chain, step) by
  [Philox](https://doi.org/10.1145/2063384.2063405), the counter-based generator that NumPy also offers. Chains share nothing, so they run in
  parallel and can be repeated one by one.
* **One source, two devices.** The same C++ header is compiled for the processor and for Metal, with integer decisions only. Both
  give the same path bit for bit, in the same unified memory.
* **Engines**: exact rejection, exact Gillespie, tau-leaping, Gaussian approximation, mean-field equation.

Details, costs and limits: [docs/ALGORITHM.md](docs/ALGORITHM.md).

## Long runs, here or on a server

A run is a small TOML file. Its text, the version and the machine are saved with the result.

```bash
ssh server 'cd SCRWalk && uv sync && nohup uv run scrwalk run.toml -o result.npz > run.log 2>&1 &'
SCRWALK_THREADS=16 uv run scrwalk run.toml                   # leave room for others
uv run scrwalk run.toml --first-chain 1000 -o part2.npz     # the next chains, on a second machine
```

The same files and scripts run on Linux and macOS. `device = "auto"` uses the GPU of a Mac and the processor elsewhere, with the
same paths.

To repeat a result, keep the seed, the version and the list of output times. Change the seed only to get independent chains.

## Reading other complexes

[GUDHI](https://gudhi.inria.fr) and [TopoNetX](https://jmlr.org/papers/v25/24-0110.html) build many more kinds of complexes. Write
their triangles as lines `a b c` and load them with `Complex.from_triangles(path)`. We found no library that simulates this walk.

## Development

```bash
uv run pytest                  # about half a minute; the GPU tests run on a Mac
uv run ruff check . && uv run ruff format .
uv run clang-format -i src/* include/scrwalk/* metal/*
uv run python examples/benchmark.py --plot
```

GitHub only lints and runs the unit tests, on Linux. Python packages are pinned in `uv.lock`, the C++ standard and CMake in
`CMakeLists.txt`, and the C++ code has no third-party dependency.

## History and credits

* **Model, theorems and annealing method**: Bonis, Decreusefond, Tran and Zhang, article above.
* **First version (2022)**: Christophe Vuong, in C++ with GUDHI, CGAL, Boost, FLINT and LinBox, with plotting code adapted from
  Zhihan Zhang. It is in the history, at commit `f2e157e`. The two-hole example comes from it.
* **Version 2** is a rewrite. In 2022, the integer walk chose its jump without the weight `|⟨∂τ, σ⟩|` or the orientation of the
  triangles, so it was not the walk of the article. The walk modulo 2 was correct. Both are now tested against the exact law.
* **Random complexes**: N. Linial and R. Meshulam, *Homological connectivity of random 2-complexes*, Combinatorica 26 (2006),
  [doi:10.1007/s00493-006-0027-9](https://doi.org/10.1007/s00493-006-0027-9).
* **Sampling methods**: references in [docs/ALGORITHM.md](docs/ALGORITHM.md#references).

```bibtex
@misc{bonis2024random,
  title = {Random walks on simplicial complexes},
  author = {Thomas Bonis and Laurent Decreusefond and Viet Chi Tran and Zhihan Iris Zhang},
  year = {2024},
  eprint = {2404.08803},
  archivePrefix = {arXiv}
}
```

License: [BSD 3-Clause](LICENSE).
