# Measured speed

![Speed of the processor and of the GPU against the number of chains](images/benchmark.png)

## 1. Machine

| | |
| --- | --- |
| chip | Apple M3 Pro: 5 performance cores, 6 efficiency cores, 14 GPU cores |
| memory | 18 GB, shared by the processor and the GPU |
| system | macOS 27.2.1, on battery when checked just after the runs |
| compiler | Apple clang 21.0.0, CMake build type `Release` |
| flags | `-O3 -DNDEBUG -std=c++20 -march=native` |
| Python | 3.13.15, NumPy 2.6.0 |

## 2. Method

The script is `examples/benchmark.py`, run on 2027-01-01. The complex is the full complex on 64 vertices (2016 edges, 41 664
triangles), and each edge starts with density 0.38. Each point is a single run of at least 0.5 s after a short warm-up. The time step
of tau-leaping is 0.02. The processor uses all its threads. The machine was in ordinary use, with other programs open.

The processor and the GPU were measured in two separate runs, a few minutes apart (see section 4).

* A **jump** changes the cycle.
* An **update** is a proposal for rejection, a jump drawn for Gillespie, and a triangle examined during one time step for
  tau-leaping. Updates per second therefore compare two devices for one engine, not two engines.

Tau-leaping on the GPU does not count its jumps. A test checks that its states are those of the processor, so it follows the same path.

## 3. Results

Millions of updates per second:

| chains | `rejection`, processor | `rejection`, GPU | `gillespie`, processor | `tau_leap`, processor | `tau_leap`, GPU |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 76.3 | 1.1 | 0.5 | 135.9 | 2229.7 |
| 4 | 275.0 | 3.7 | 1.8 | 526.2 | 5665.4 |
| 16 | 468.8 | 10.3 | 3.0 | 855.1 | 10192.3 |
| 64 | 509.5 | 31.3 | 3.4 | 973.9 | 12927.9 |
| 256 | 498.4 | 106.3 | 3.5 | 1005.8 | 14416.1 |
| 1024 | 517.0 | 162.7 | 3.3 | 943.9 | 14123.4 |
| 4096 | 497.4 | 506.9 | 2.3 | 962.8 | 13935.3 |

Millions of jumps per second:

| chains | `rejection`, processor | `rejection`, GPU | `gillespie`, processor | `tau_leap`, processor | `tau_leap`, GPU |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 6.94 | 0.10 | 0.47 | 0.04 | not counted |
| 4 | 25.01 | 0.35 | 1.78 | 0.14 | not counted |
| 16 | 42.76 | 1.11 | 2.97 | 0.22 | not counted |
| 64 | 47.14 | 3.39 | 3.36 | 0.25 | not counted |
| 256 | 47.75 | 11.26 | 3.47 | 0.25 | not counted |
| 1024 | 55.04 | 19.40 | 3.34 | 0.24 | not counted |
| 4096 | 61.86 | 61.77 | 2.32 | 0.24 | not counted |

## 4. Variation between runs

Rejection on the processor was measured three times on the same day, in millions of proposals per second:

| chains | first run | second run | third run (kept) |
| ---: | ---: | ---: | ---: |
| 1 | 79.0 | 51.5 | 76.3 |
| 4 | 286.1 | 170.0 | 275.0 |
| 16 | 469.2 | 239.3 | 468.8 |
| 64 | 534.1 | 201.4 | 509.5 |
| 256 | 545.5 | 292.2 | 498.4 |
| 1024 | 504.9 | 268.6 | 517.0 |
| 4096 | 516.8 | 443.3 | 497.4 |

The second run was up to about 2.7 times slower than the first, because the test suite was running at the same time. Its processor
values are not used. The third run agrees with the first within about 10 %. The GPU values come from the second run. Its first GPU points
(rejection, up to 16 chains) may also have been disturbed. Read all these numbers as orders of magnitude.

## 5. Which engine and device to choose

Updates per second do not compare engines. What counts is the simulated time. Take one unit of time of the benchmark (rates divided by
64, the number of vertices) for one chain:

* It holds about 500 jumps. This comes from the jumps and the updates of tau-leaping on the processor.
* Exact rejection on the processor makes 47 to 62 million jumps per second from 64 chains on. It simulates about 100 thousand units
  per second.
* Tau-leaping with step 0.02 examines 50 × 41 664 = 2.1 million triangles per unit. At 14.4 billion per second, the GPU simulates about
  7 thousand units per second, and the result is approximate.

So, for this complex and this machine:

* **Exact rejection on the processor is the first choice.** It is more than ten times faster than tau-leaping on the GPU for the same
  simulated time.
* With 4096 chains, rejection is as fast on the GPU as on the processor. More chains were not measured.
* Tau-leaping on the GPU is about 14 times faster than on the processor. It can only beat rejection when each triangle fires often
  during a step, that is with large coefficients. This was not measured. A larger step is faster, with a larger error.
* Gillespie makes fewer jumps per second than rejection here. It is meant for sparse chains, which were not measured.

## 6. Adding another machine

```bash
uv sync
uv run python examples/benchmark.py | tee benchmark.txt
```

With `--plot`, the script also replaces `docs/images/benchmark.png`. Run nothing else meanwhile. On a shared server, set
`SCRWALK_THREADS` and report it. On Linux, `lscpu`, `free -h` and `c++ --version` give the setup; only the processor is measured.

```text
processor (cores, threads):
GPU, or none:
memory:
system:
compiler and flags:
Python, NumPy:
SCRWALK_THREADS, or all threads:
date, other load:
```
