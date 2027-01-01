"""Checks each engine against something computed independently. Run: pytest tests"""

import numpy as np
import pytest
import scrwalk as sw
from scipy.linalg import expm
from scipy.stats import ks_2samp

DEVICES = ["cpu"] + (["metal"] if sw.metal_device() else [])


def up_laplacian(c: sw.Complex) -> np.ndarray:
    d = np.stack([c.boundary(t) for t in range(len(c.cofaces))], 1)
    return d @ d.T


def exact_law(c: sw.Complex, start: np.ndarray, time: float) -> dict[tuple, float]:
    """Law of the walk from its full generator, by enumerating the (finite) state space."""
    d = [c.boundary(t) for t in range(len(c.cofaces))]
    states, index, rows = [tuple(start)], {tuple(start): 0}, []
    for i, s in enumerate(states):
        for b in d:
            w = int(b @ np.array(s))
            if w:
                new = tuple(np.array(s) - np.sign(w) * b)
                if new not in index:
                    index[new] = len(states)
                    states.append(new)
                rows.append((i, index[new], abs(w)))
        assert len(states) < 3000, "infinite or large state space"
    q = np.zeros((len(states),) * 2)
    for i, j, rate in rows:
        q[i, j] += rate
        q[i, i] -= rate
    return dict(zip(states, expm(q * time)[0], strict=True))


def distance(c, walk, law) -> float:
    seen, counts = np.unique(walk.state, axis=0, return_counts=True)
    empirical = {tuple(s): n / len(walk.state) for s, n in zip(seen, counts, strict=True)}
    return 0.5 * sum(abs(empirical.get(s, 0) - law.get(s, 0)) for s in empirical.keys() | law.keys())


def test_philox_reference_vectors():
    # Random123 known-answer tests, philox4x32 with 10 rounds
    assert sw.philox([0] * 4, [0] * 2) == [0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8]
    assert sw.philox([0xFFFFFFFF] * 4, [0xFFFFFFFF] * 2) == [0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD]
    assert sw.philox([0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344], [0xA4093822, 0x299F31D0]) == [
        0xD16CFE09,
        0x94FDCCEB,
        0x5001E420,
        0x24126EA1,
    ]


@pytest.fixture(scope="module")
def strip(tmp_path_factory):
    """An annulus of six triangles: one hole, and a small state space."""
    path = tmp_path_factory.mktemp("c") / "strip.txt"
    path.write_text("0 1 3\n1 3 4\n1 2 4\n2 4 5\n0 2 5\n0 3 5\n")
    return sw.Complex.from_triangles(path)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("engine", ["rejection", "gillespie"])
def test_exact_engines_follow_the_generator(strip, engine, device):
    if engine == "gillespie" and device == "metal":
        pytest.skip("CPU only")
    start = strip.hole_cycles()[0]
    law = exact_law(strip, start, 0.4)
    walk = sw.Walk(strip, 200_000, start, seed=1, device=device)
    for _ in range(4):  # stopping and restarting must not change the law
        walk.advance(0.1, engine)
    noise = 0.4 * sum(np.sqrt(v / 200_000) for v in law.values())  # expected distance of a perfect sampler
    assert distance(strip, walk, law) < 1.5 * noise + 1e-3


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("engine", ["rejection", "gillespie", "tau_leap"])
def test_mean_is_the_heat_flow(engine, device):
    if engine == "gillespie" and device == "metal":
        pytest.skip("CPU only")
    c = sw.Complex.linial_meshulam(9, 0.5, seed=3)
    start = c.boundary(0) + c.boundary(5)
    mean = c.expected(start, 0.15)
    np.testing.assert_allclose(mean, expm(-0.15 * up_laplacian(c)) @ start, atol=1e-6)
    walk = sw.Walk(c, 100_000, start, seed=2, device=device).advance(0.15, engine, 0.0005)
    error = np.abs(walk.state.mean(0) - mean) / (walk.state.std(0) / np.sqrt(len(walk.state)) + 1e-9)
    assert error.max() < 4.5 + 1.0 * (engine == "tau_leap")


@pytest.mark.parametrize("engine", ["rejection", "gillespie", "tau_leap"])
def test_homology_class_is_kept(engine):
    c = sw.Complex.rips(90, 0.45, [(0, 0, 0.6)], seed=4)
    cycles = c.hole_cycles()
    assert len(cycles) >= 1 and all(c.is_cycle(z) for z in cycles)
    walk = sw.Walk(c, 8, cycles[0], seed=5).advance(1.0, engine, 0.01)
    assert all(c.is_cycle(z) for z in walk.state)
    boundaries = np.stack([c.boundary(t) for t in range(len(c.cofaces))], 1).astype(float)
    moved = (walk.state - cycles[0]).T.astype(float)
    residual = moved - boundaries @ np.linalg.lstsq(boundaries, moved, rcond=None)[0]
    assert np.abs(residual).max() < 1e-8 and np.abs(moved).max() > 0


def test_betti_numbers():
    for c in (sw.Complex.torus(6, 6), sw.Complex.linial_meshulam(7), sw.Complex.clique(25, 0.3, seed=1)):
        d1 = np.zeros((c.vertex_count, len(c.faces)))
        d1[c.faces[:, 0], range(len(c.faces))], d1[c.faces[:, 1], range(len(c.faces))] = -1, 1
        rank = np.linalg.matrix_rank
        d2 = np.stack([c.boundary(t) for t in range(len(c.cofaces))], 1)
        assert np.abs(d1 @ d2).max() == 0
        assert len(c.hole_cycles()) >= len(c.faces) - rank(d1) - rank(d2)  # equality without 2-torsion
    assert len(sw.Complex.torus(6, 6).hole_cycles()) == 2


def test_order_two_walk():
    c = sw.Complex.linial_meshulam(7, 1.0, order=2)
    start = c.boundary(0)
    walk = sw.Walk(c, 50_000, start, seed=6).advance(0.05)
    assert all(c.is_cycle(z) for z in walk.state[:20])
    assert np.abs(walk.state.mean(0) - c.expected(start, 0.05)).max() < 0.02


def test_mod2_is_a_subset_walk():
    c = sw.Complex.torus(6, 6)
    a = sw.Walk(c, 4000, c.disc(1.5), seed=7, mod2=True).advance(0.5)
    b = sw.Walk(c, 4000, c.disc(1.5), seed=8, mod2=True).advance(0.5, "gillespie")
    assert set(np.unique(a.state)) <= {0, 1}
    assert ks_2samp(a.state.sum(1), b.state.sum(1)).pvalue > 1e-3


def test_same_seed_same_path_and_independent_chains():
    c = sw.Complex.linial_meshulam(12)
    a, b = (sw.Walk(c, 2000, density=0.4, seed=9, rate_scale=1 / 12).advance(1.0).state.copy() for _ in range(2))
    assert np.array_equal(a, b)
    x = np.abs(a).sum(1).astype(float)
    assert abs(np.corrcoef(x[:-1], x[1:])[0, 1]) < 0.08


@pytest.mark.parametrize("engine", ["rejection", "gillespie", "tau_leap"])
def test_an_ensemble_can_be_split_over_machines(engine):
    c = sw.Complex.linial_meshulam(12)
    options = {"density": 0.4, "seed": 5, "rate_scale": 1 / 12}
    whole = sw.Walk(c, 10, **options).advance(1.0, engine, 0.05).state
    parts = [sw.Walk(c, 5, **options, first_chain=i).advance(1.0, engine, 0.05).state for i in (0, 5)]
    assert np.array_equal(whole, np.concatenate(parts))


@pytest.mark.skipif("metal" not in DEVICES, reason="no Apple GPU")
@pytest.mark.parametrize("engine", ["rejection", "tau_leap"])
@pytest.mark.parametrize("mod2", [False, True])
def test_gpu_and_cpu_follow_the_same_path(engine, mod2):
    if mod2 and engine == "tau_leap":
        pytest.skip("integer coefficients only")
    c = sw.Complex.linial_meshulam(20, 0.6, seed=1)
    walks = [sw.Walk(c, 300, density=0.3, seed=10, rate_scale=1 / 20, mod2=mod2, device=d) for d in ("cpu", "metal")]
    for _ in range(3):
        for w in walks:
            w.advance(0.7, engine, 0.01)
        assert np.array_equal(walks[0].state, walks[1].state)
    if engine == "rejection":
        assert np.array_equal(walks[0].counters()["proposals"], walks[1].counters()["proposals"])


def test_automatic_device_gives_the_same_path():
    c = sw.Complex.linial_meshulam(12)
    a, b = (sw.Walk(c, 50, density=0.4, seed=3, device=d).advance(0.1).state for d in ("cpu", "auto"))
    assert np.array_equal(a, b)


def test_tau_leaping_error_shrinks_with_the_step():
    c = sw.Complex.linial_meshulam(16)
    exact = sw.Walk(c, 20_000, density=0.3, seed=11, rate_scale=1 / 16).advance(2.0).law().mean(0)
    gaps = [
        np.abs(
            sw.Walk(c, 20_000, density=0.3, seed=12, rate_scale=1 / 16).advance(2.0, "tau_leap", h).law().mean(0)
            - exact
        ).sum()
        for h in (0.4, 0.1, 0.01)
    ]
    assert gaps[0] > gaps[1] > gaps[2] and gaps[2] < 0.01


def test_langevin_mean():
    c = sw.Complex.linial_meshulam(8)
    start = 40 * c.boundary(0)
    z = c.langevin(np.repeat(start[None], 20_000, 0), 0.05, 0.0005, seed=13)
    assert np.abs(z.mean(0) - c.expected(start, 0.05)).max() < 0.5


def test_mean_field_mass_and_annealing():
    law = sw.mean_field(0.01, 40)
    assert abs(law.sum() - 1) < 1e-9 and abs(law[8] - 0.6159) < 1e-3
    c = sw.Complex.rips(120, 0.4, [(0, 0, 0.5)], seed=2)
    start = sw.Walk(c, 1, c.hole_cycles()[0], seed=3).advance(0.5).state[0]
    best, energy = c.anneal(start, restarts=16, steps=20_000)
    assert all(c.is_cycle(z) for z in best)
    assert np.abs(best).sum(1).min() < np.abs(start).sum() and (energy[:, 0] == np.abs(start).sum()).all()


def test_noise_is_below_dissipation_on_a_surface():
    """Part A of docs/PROOF.md, step 2: sum of |w| <= 2 (sum of z^2), with equality of the two dissipation formulas."""
    c = sw.Complex.torus(10, 10)
    d = np.stack([c.boundary(t) for t in range(len(c.cofaces))], 1)
    assert (np.abs(d).sum(1) == 2).all()
    rng = np.random.default_rng(1)
    for _ in range(20):
        h = rng.integers(-2, 3, size=d.shape[1])
        z = d @ h
        w = d.T @ z
        assert h @ w == z @ z and np.abs(w).sum() <= 2 * (z @ z)


def test_remark_on_theorem_45():
    c = sw.Complex.linial_meshulam(4)
    edge = c.faces.tolist().index([2, 3])
    start = c.boundary(c.cofaces.tolist().index([0, 1, 2]))
    state = sw.Walk(c, 200_000, start, seed=1).advance(0.01).state
    assert (state[:, edge] == 1).mean() > 0.008  # grows at rate +1
    assert -(up_laplacian(c) @ (start == 1))[edge] == -1  # the equation (88) would make it negative
