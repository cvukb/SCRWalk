# Two conjectures on the walk, and a proposed proof of each

> **Status.** These proofs were written for this repository. They have been checked against simulations
> (`tests/test_scrwalk.py`, `examples/figures.py`), **not by a referee and not by a proof assistant**. Please read
> them as a proposal. Theorem and equation numbers refer to version 2 of
> [Bonis, Decreusefond, Tran and Zhang, arXiv:2404.08803](https://arxiv.org/abs/2404.08803).

* **Part A** proves Conjecture 33 of the article: on the torus, the flat norm of the rescaled walk stays bounded.
  Theorem 36 then holds without that assumption, for initial cycles of bounded length. Its open question, uniqueness
  of the limit, stays open.
* **Part B** proves, on every finite time interval, the mean-field equation observed in our simulations on dense
  complexes. What happens for long times stays a conjecture.

**Notation.** The walk sends a k-chain `z` with integer coefficients to `z − sgn(w) ∂τ` at rate `|w|`, with
`w = w_τ(z) = ⟨∂τ, z⟩`, for each (k+1)-simplex `τ`.

## Part A. The flat norm stays bounded (Conjecture 33)

Let `C` be the regular triangulation, with edges of length ℓ, of a flat torus of area `𝒜`. Triangles are oriented
coherently. Time is accelerated by `c/ℓ²`, for a constant `c`. Write `‖·‖` for the mass of a chain: length of its
edges, or area of its triangles, counted with multiplicity. It is equivalent to the norms of the article, with
constants that do not depend on ℓ.

> **Theorem A.** There is a constant `K`, which depends on the torus and on `c` only, such that for every ℓ, every
> `T > 0` and every initial cycle `X₀` with integer coefficients,
>
> `E[ sup_{t ≤ T} ‖X_t‖_F ] ≤ K (1 + √T) E‖X₀‖`.

So Conjecture 33 holds as soon as `sup_n E‖X₀ⁿ‖ < ∞`, which is condition (54) of the article.

### Step 1. Write the walk as a height function

Let `v` be the displacement of `X₀` in the universal cover (its homology class), and let `ξ` be the chain
`ξ_e = ⟨v, e⟩ / (√3 𝒜)`, where `e` also denotes the edge vector. Then:

* `ξ` is a cycle, since the six edge vectors around a vertex add up to zero;
* `⟨∂τ, ξ⟩ = 0` for every triangle, since its three edge vectors add up to zero;
* `ξ` is homologous to `X₀` with real coefficients. Indeed `Σ_e e eᵀ = √3 𝒜 · Id`, so both have displacement `v`;
* `|ξ|² := Σ_e ξ_e² = |v|² / (√3 𝒜)` and `‖ξ‖ ≤ 2|v|`. Neither depends on ℓ. Also `|v| ≤ ‖X₀‖`.

So `X₀ = ξ + ∂h₀` for some `h₀` of mean zero, a real function on the triangles. A jump of the walk at `τ` is the jump
`h(τ) → h(τ) − sgn(w_τ)`. Hence `X_t = ξ + ∂h_t` at all times.

### Step 2. The L² norm of the height is almost a supermartingale

Let `S_t = Σ_τ |τ| h_t(τ)² = ‖h_t‖²_{L²}`, where `|τ| = √3 ℓ²/4` is the area of a triangle. Since `(h − s)² − h² =
1 − 2hs` for `s = ±1`, the generator of the accelerated walk gives

`𝓐S = (c/ℓ²) |τ| Σ_τ ( |w_τ| − 2 h(τ) w_τ )`.

1. **Dissipation.** `Σ_τ h(τ) w_τ = ⟨∂h, X⟩ = ⟨X − ξ, X⟩ = Σ_e X_e² − |ξ|²`. The last equality uses
   `⟨ξ, ∂h⟩ = Σ_τ h(τ)⟨∂τ, ξ⟩ = 0`.
2. **Noise.** Each edge belongs to exactly two triangles, so `Σ_τ |w_τ| ≤ Σ_τ Σ_{e ∈ τ} |X_e| = 2 Σ_e |X_e|`.
3. **Integrality.** `X_e` is an integer, so `|X_e| ≤ X_e²`. **The noise is at most the dissipation.**

Therefore `𝓐S ≤ (c/ℓ²)(√3 ℓ²/4) · 2|ξ|² = (√3/2) c |ξ|² =: a`, and `a` does not depend on ℓ. In particular `S` is a
supermartingale when the cycle is homologous to zero.

### Step 3. Maximal inequality

`M_t = S_t + a(T − t)` is a nonnegative local supermartingale on `[0, T]`, so a supermartingale (Fatou). Given `X₀`,
the maximal inequality gives `P(sup M ≥ λ²) ≤ min(1, M₀/λ²)`. Integrating over `λ`,

`E[ sup_{t ≤ T} √S_t | X₀ ] ≤ 2 √(S₀ + aT)`.

### Step 4. Conclusion

* In the definition (52) of the flat norm, take `Δ = h_t`. By Cauchy and Schwarz,
  `‖X_t‖_F ≤ ‖ξ‖ + Σ_τ |τ||h_t(τ)| ≤ 2‖X₀‖ + √(𝒜 S_t)`.
* See `h₀` as a function on the torus, constant on each triangle. Its total variation is `‖∂h₀‖ ≤ ‖X₀‖ + ‖ξ‖ ≤
  3‖X₀‖`. In dimension 2, a function of bounded variation with mean zero satisfies `‖h₀‖_{L²} ≤ C ‖Dh₀‖`
  (Sobolev–Poincaré inequality). So `√S₀ ≤ 3C‖X₀‖`, and `√a ≤ C′‖X₀‖`.

Step 3 and these two bounds give Theorem A. ∎

### Remarks

* The proof uses integer coefficients and the fact that an edge lies in at most two triangles. It works for other
  surfaces, and for (k+1)-dimensional complexes in which a k-simplex has at most two cofaces, as long as the harmonic
  part has a bounded square norm. With `D` cofaces per face, the noise is `D Σ|X_e|` and the balance fails for
  `D > 2`. Part B is that other regime.
* It bounds the area, not the length. The simulation below shows the length growing as the mesh shrinks.

![Filling and length of the walk on three meshes](images/flat_norm.png)

*Regular torus, 200 chains, same initial disc, bars: two standard errors. Left: `√S`, with the height centred. Right:
length of the cycle.*

## Part B. The mean-field equation on dense complexes

Take `k = 1` and the Linial–Meshulam complex: `n` vertices, all the edges, each triangle present independently with
probability `p ∈ (0, 1]`. Rates are divided by `n`. The coefficients at time 0 are independent, with a symmetric law
`ν` on the integers that has a finite second moment. (The initial chain need not be a cycle.)

Let `μ_t` be the solution started at `ν` of the **mean-field equation**: for every bounded `φ`,

`d/dt ⟨μ_t, φ⟩ = p Σ_{x,a,b} μ_t(x) μ_t(a) μ_t(b) |x+a+b| ( φ(x − sgn(x+a+b)) − φ(x) )`.

An edge sees two other edges of a random triangle, as if they were independent copies of itself.

> **Theorem B.** For every `t ≥ 0`, the empirical law of the coefficients of `X_tⁿ` converges in probability to
> `μ_t`. The coefficients of any finite number of distinct edges are asymptotically independent, with law `μ_t`.

### Step 1. Truncated rates and pattern densities

Fix `R` and replace the rates `|w|` by `|w|_R = min(|w|, R)`. Let `F` be a finite graph, `H` a set of triangles on its
vertices, and `Φ` a bounded function of the coefficients on `E(F)`. Let

`t_n(F, H, Φ) = n^{−v(F)} Σ_ψ 1{ψ(H) present} Φ(X on ψ(E(F)))`,

summed over the injective maps `ψ` from the vertices of `F` to those of the complex. For an edge `e` of `F`, let `F⁺_e` be
`F` with a new vertex joined to both ends of `e`, and let

`B_eΦ = |x_e+a+b|_R ( Φ(x_e − sgn(x_e+a+b)) − Φ(x_e) )`,

where `a, b` are the coefficients of the two new edges. Then `‖B_eΦ‖ ≤ 2R‖Φ‖`, and

`𝓐 t_n(F, H, Φ) = Σ_e t_n(F⁺_e, H ∪ {new triangle}, B_eΦ) + O(1/n)`.

The error comes from the triangles whose three vertices lie in `ψ(F)`: there are `O(1)` of them, each with rate
at most `R/n`. A jump changes three edges, so it moves `t_n` by `O(n^{−2})`, while the total rate is `O(R n²)`. The
martingale part has quadratic variation `O(n^{−2})`, and vanishes.

### Step 2. The limit solves the same hierarchy, and it is unique

Let `μᴿ_t` solve the mean-field equation with `|·|_R`, and `t_∞(F, H, Φ) = p^{|H|} ⟨(μᴿ_t)^{⊗E(F)}, Φ⟩`. It satisfies
the hierarchy without the error term: `μᴿ_t` stays symmetric, so the orientation of the new edges does not matter.
At time 0, `t_n → t_∞` in probability, by independence and a variance bound.

Let `D_n(Φ, t) = E|t_n − t_∞|`. Integrating both hierarchies and subtracting, `D_n(Φ, t) ≤ D_n(Φ, 0) + o(1) + ∫₀ᵗ Σ_e
D_n(B_eΦ, s) ds`. Iterate `m` times. The pattern gains two edges at each step, so

`limsup_n D_n(Φ, t) ≤ 2‖Φ‖ · (e(F)(e(F)+2)···(e(F)+2m−2) / m!) · (2Rt)^m`.

The right-hand side tends to 0 as `m → ∞` when `4Rt < 1`. So the convergence holds on `[0, 1/(5R)]` for **every** pattern
and every `Φ`. The length of that interval does not depend on the pattern, so the argument can be repeated from its
end, and covers every finite time.

### Step 3. Remove the truncation

A jump with weight `w` changes `Σ_e X_e²` by `3 − 2|w|`, and `|w|(3 − 2|w|) ≤ 1` for an integer `w`. So

`n^{−2} E Σ_e X_e(t)² ≤ n^{−2} E Σ_e X_e(0)² + t/6`,

uniformly in `n` and `R`, with or without truncation. Drive the two walks by the same Poisson clocks. Their mean
distance `δ(t) = n^{−2} E Σ_e |X_e − Xᴿ_e|` satisfies `δ′ ≤ K(δ + K_T/R)`, because the rates are Lipschitz functions
of the coefficients, and are changed only where `|w| > R`. Gronwall's lemma gives `δ ≤ K_T/R` on `[0, T]`, uniformly
in `n`. The same coupling shows that `μᴿ_t → μ_t`, and that the mean-field equation has one solution with a bounded
second moment. Let `n → ∞`, then `R → ∞`. ∎

![Simulation against the mean-field equation](images/mean_field.png)

### What remains open

* **Existence, uniqueness and stability of a nonzero equilibrium of the mean-field equation.** Numerically, every nonzero
  symmetric start reaches the same law: `P(0) = 0.6159`, `P(±1) = 0.3760`, `P(±2) = 0.0082`. The value of `p` only changes the
  speed.
* **Long times.** On a finite complex the null chain absorbs a cycle homologous to zero (Remark 23), so the 38 %
  plateau is a long-lived state, not an equilibrium. How its lifetime grows with `n` is not proved.
* **A start from a single triangle.** The null law is an unstable equilibrium of the mean-field equation, so the walk needs a time of
  order `log n` to fill the complex. Theorem B covers fixed times only.

## A remark on Theorem 45

Theorem 18 says that the mean of a coefficient follows `−L↑`. Simulations confirm it, and `Complex.expected` uses it.
Theorem 45 states the same equation for `ω(t) = P(coefficient = 1)`. Its proof treats a positive part as a linear
function. On the full complex with four vertices, start from `∂[0,1,2]`. The equation gives derivative `−1` at time 0 for
the edge `[2,3]`, whose probability starts at 0, while the walk gives `+1`. The identity seems to hold for the mean
of the signed coefficient only (see `test_remark_on_theorem_45`).
