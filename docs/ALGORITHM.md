# How the chains run in parallel

The walk ([Bonis, Decreusefond, Tran, Zhang 2024](https://arxiv.org/abs/2404.08803)) lives on the integer k-chains of a
finite simplicial complex. For each (k+1)-simplex `τ` (a "coface"), independently:

> at rate `|w|`, where `w = ⟨∂τ, σ⟩`, replace `σ` by `σ − sgn(w) ∂τ`.

It stays in the homology class of its start. All the cost is in choosing the next `τ`.

## 1. Random numbers without a state

A sequential generator (Mersenne Twister, `rand()`) forces chains to share a state, or to store one each. SCRWalk uses a
**counter-based generator**, Philox4x32-10 [1]: a fixed function that scrambles 128 bits of counter under a 64-bit
key. The random number is a function of its address.

| counter word | content |
| --- | --- |
| 0, 1 | index of the proposal (or coface block and time step for tau-leaping) |
| 2 | index of the chain |
| 3 | purpose: jump, tau-leaping, Gaussian noise, start, annealing |
| key | seed |

Consequences:

* **Parallel chains need no communication.** Chain 17 gives the same path alone, among 4096 others, on any number of
  threads, or on the second of two servers (`first_chain`).
* **The numbers are computed by blocks.** Sixteen consecutive counters go through the ten rounds side by side, in plain loops that the
  compiler turns into SIMD instructions (NEON, AVX2, AVX-512).
* **A GPU thread needs 8 bytes of random state**, the index of its next proposal.

## 2. One source for the processor and the GPU

`include/scrwalk/kernel_core.h` is compiled twice: as C++20 and as Metal. It decides jumps **with integers only**.
Exponential clocks come from a table of logarithms in fixed point (24 fractional bits), and acceptance from the high
half of a 64-bit product. Floating-point rounding differs between chips and integers do not, so both devices
produce **the same path, bit for bit**. A test compares them (`test_gpu_and_cpu_follow_the_same_path`).

On Apple silicon, the processor and the GPU share their memory. The arrays are allocated on page boundaries and given to
Metal without a copy (`newBufferWithBytesNoCopy`), and `Walk.state` is a NumPy view of the same pages. The Metal source is
compiled at run time, so Xcode is not needed.

## 3. Engines

| engine | law | cost | use it for |
| --- | --- | --- | --- |
| `rejection` | exact¹ | `O(1)` per proposal, `N·(k+2)·max∣σ∣ / Σ∣w∣` proposals per jump | dense chains; GPU for thousands of chains only |
| `gillespie` | exact¹ | `O(D log N)` per jump, no rejection | sparse chains on large complexes |
| `tau_leap` | error `O(step)` | `O(N)` per step, whatever the number of jumps | large coefficients, when each coface fires often in a step; GPU |
| `langevin` | Gaussian approximation | `O(N)` per step | large coefficients |
| `expected` | exact mean, no noise | `O(N)` per step | checks, heat flow `exp(−tL↑)` |
| `mean_field` | limit `n → ∞` | independent of `n` | dense complexes ([proof](PROOF.md)) |
| `anneal` | not the walk: an optimiser | `O(D log N)` per step | tight cycles around holes |

Measured speeds: [PERFORMANCE.md](PERFORMANCE.md).

`N` is the number of cofaces and `D` the number of cofaces per face.
¹ Up to the generator and the 24-bit clock: each waiting time is rounded by less than one part in a million of its mean in
ordinary use. Events are never skipped.

**Rejection** thins a Poisson clock [2]. All the weights are at most `b = (k+2)·max|σ|`, so `N` clocks of rate `b` are
merged into one of rate `N·b`. Each ring draws a uniform `τ` and accepts it with probability `|w|/b`. The maximum is only
allowed to grow during a run, and is recomputed between two runs, so that the bound always holds.

**Gillespie** [3] draws the next jump directly, with probability proportional to `|w|`. The weights sit in a binary indexed tree
(Fenwick tree), and a jump updates only the cofaces that share a face with `τ`.

**Tau-leaping** [4, 5] freezes the weights during a time step and fires `τ` a Poisson number of times. It adds boundaries
only, so the result **is still an integer cycle of the right homology class**. One Philox block serves four cofaces. A weight
above 64 is clipped and counted (`counters()["overflows"]`); reduce the step if that happens.

**Annealing** is Section 5 of the article, with energy `Σ|σ_e|` and temperature `T₀ αᵐ`. Restarts run in parallel.

## 4. Starting cycles without huge coefficients

The 2022 code solved for the kernel of the Laplacian with exact rational arithmetic (FLINT, LinBox), which gives cycles with
very large coefficients, as the article reports. Here, homology is reduced modulo 2 to find which edges close a new class. Each
of these edges is closed by a path in a spanning forest. The result has coefficients in `{−1, 0, 1}` and needs no library.
Modulo 2, the count can exceed the rational Betti number if the complex has 2-torsion.

## 5. What is checked

| property | test |
| --- | --- |
| Philox equals the published reference vectors | `test_philox_reference_vectors` |
| exact engines follow the full law, `exp(tQ)` computed on an enumerated state space | `test_exact_engines_follow_the_generator` |
| the mean is the heat flow (Theorem 18) | `test_mean_is_the_heat_flow` |
| the homology class is kept (Theorem 17) | `test_homology_class_is_kept` |
| the tau-leaping error shrinks with the step | `test_tau_leaping_error_shrinks_with_the_step` |
| split ensembles, repeated runs, processor and GPU agree exactly | three tests |

## References

1. J. K. Salmon, M. A. Moraes, R. O. Dror, D. E. Shaw, *Parallel random numbers: as easy as 1, 2, 3*, SC'11.
   [doi:10.1145/2063384.2063405](https://doi.org/10.1145/2063384.2063405)
2. P. A. W. Lewis, G. S. Shedler, *Simulation of nonhomogeneous Poisson processes by thinning*, Naval Research Logistics
   Quarterly 26 (1979). [doi:10.1002/nav.3800260304](https://doi.org/10.1002/nav.3800260304)
3. D. T. Gillespie, *Exact stochastic simulation of coupled chemical reactions*, J. Phys. Chem. 81 (1977).
   [doi:10.1021/j100540a008](https://doi.org/10.1021/j100540a008)
4. D. T. Gillespie, *Approximate accelerated stochastic simulation of chemically reacting systems*, J. Chem. Phys. 115 (2001).
   [doi:10.1063/1.1378322](https://doi.org/10.1063/1.1378322)
5. Y. Cao, D. T. Gillespie, L. R. Petzold, *Efficient step size selection for the tau-leaping simulation method*, J. Chem. Phys.
   124 (2006). [doi:10.1063/1.2159468](https://doi.org/10.1063/1.2159468)
